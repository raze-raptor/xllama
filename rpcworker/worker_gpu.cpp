// Stage-2 GPU worker device. See worker_gpu.h.
//
// The RPC server (ggml-rpc.cpp) hands this device's backend a FULLY PRE-ALLOCATED
// graph (the client's scheduler already placed every tensor in the remote buffer,
// which is this device's default buffer type). So we cannot run a reallocating
// ggml_backend_sched; instead we:
//   1. re-place each supported MUL_MAT weight into ggml_d3d12_weights_buft() once,
//      cached by the weight's stable data address (resident across tokens), then
//   2. dispatch each graph node to D3D12 when it supports the op, else to CPU.
// On the Series S the remote buffer is D3D12's host buft (GPU-readable unified
// memory), so no activation copies are needed between the two backends.

#include "ggml.h"
#include "ggml-impl.h"       // full struct ggml_cgraph (nodes/n_nodes)
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "xllama/ggml_d3d12.h"

using xllama::ggml_d3d12_register;
using xllama::ggml_d3d12_weights_buft;

#include <cstdio>
#include <map>
#include <vector>

namespace {

ggml_backend_dev_t g_gpu_dev = nullptr, g_cpu_dev = nullptr;
ggml_backend_t     g_gpu = nullptr, g_cpu = nullptr;
ggml_backend_buffer_type_t g_host_buft = nullptr;   // RPC default buffer (D3D12 host)
ggml_backend_buffer_type_t g_wbuft     = nullptr;   // D3D12 weights buffer (repacked)

struct ggml_backend_device g_dev;
struct ggml_backend        g_be;
ggml_guid g_guid = { 'X','B','O','X','0', 0,0,0, 0,0,0,0, 0,0,0,0 };

// weight data address -> repacked GPU weight; buffers kept alive here.
std::map<void *, ggml_tensor *> g_moved;
std::vector<ggml_backend_buffer_t> g_wbufs;
std::vector<ggml_context *>        g_wctxs;

long long g_tok = 0, g_gpu_matmuls = 0, g_cpu_nodes = 0, g_repacks = 0;

// Move one supported matmul weight into the D3D12 weights buffer (repack via the
// buffer's set_tensor), but only if D3D12 then accepts the op. Returns the GPU
// weight, or nullptr to leave the op on CPU.
ggml_tensor * place_weight(ggml_tensor * node) {
    ggml_tensor * w = node->src[0];
    if (!w || !w->buffer) return nullptr;
    if (w->buffer->buft == g_wbuft) return w;                 // already placed
    auto it = g_moved.find(w->data);
    if (it != g_moved.end()) return it->second;               // cached (no repack)

    struct ggml_init_params ip = { ggml_tensor_overhead() + 64, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * gw = ggml_dup_tensor(c, w);
    ggml_set_name(gw, w->name);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, g_wbuft);
    if (!b) { ggml_free(c); return nullptr; }                 // no GPU room -> CPU
    ggml_backend_tensor_set(gw, w->data, 0, ggml_nbytes(w));  // the repack

    ggml_tensor * saved = node->src[0];
    node->src[0] = gw;
    bool ok = ggml_backend_dev_supports_op(g_gpu_dev, node);  // probe, now placed
    node->src[0] = saved;
    if (!ok) { ggml_backend_buffer_free(b); ggml_free(c); return nullptr; }

    g_moved[w->data] = gw; g_wbufs.push_back(b); g_wctxs.push_back(c);
    g_repacks++;
    fprintf(stderr, "[xbox0] repack #%lld: weight '%s' (%lld bytes) host -> D3D12_Weights\n",
            g_repacks, w->name, (long long)ggml_nbytes(w));
    return gw;
}

enum ggml_status worker_graph_compute(ggml_backend_t, struct ggml_cgraph * g) {
    g_tok++;
    // 1) re-place supported matmul weights (cached across tokens)
    for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
        ggml_tensor * n = ggml_graph_node(g, i);
        if (n->op != GGML_OP_MUL_MAT) continue;
        ggml_tensor * gw = place_weight(n);
        if (gw) n->src[0] = gw;
    }
    // 2) batched dispatch: group *consecutive* same-backend nodes into one
    //    graph_compute call. Topological order means every source is already
    //    computed and lives in GPU-readable host memory. This collapses the
    //    per-node call overhead (321-671 calls/token) that dominated decode:
    //    an all-CPU-fallback graph (e.g. Q3_K, unsupported on D3D12) becomes a
    //    single CPU graph_compute, matching the plain-CPU backend.
    const int N = ggml_graph_n_nodes(g);
    struct ggml_init_params ip = { ggml_graph_overhead_custom(N, false) + ggml_tensor_overhead(), nullptr, true };
    ggml_context * gc = ggml_init(ip);
    ggml_cgraph * run = ggml_new_graph_custom(gc, N, false);
    int cur = -1; // -1 none, 0 cpu, 1 gpu
    auto flush = [&](int which) -> enum ggml_status {
        if (run->n_nodes == 0) return GGML_STATUS_SUCCESS;
        enum ggml_status st = ggml_backend_graph_compute(which == 1 ? g_gpu : g_cpu, run);
        run->n_nodes = 0; run->n_leafs = 0;
        return st;
    };
    for (int i = 0; i < N; i++) {
        ggml_tensor * n = ggml_graph_node(g, i);
        if (ggml_is_empty(n) || n->op == GGML_OP_NONE) continue;
        int b = ggml_backend_dev_supports_op(g_gpu_dev, n) ? 1 : 0;
        if (cur != -1 && b != cur) {
            enum ggml_status st = flush(cur);
            if (st != GGML_STATUS_SUCCESS) { ggml_free(gc); return st; }
        }
        cur = b;
        run->nodes[run->n_nodes++] = n;
        if (b == 1 && n->op == GGML_OP_MUL_MAT) g_gpu_matmuls++; else g_cpu_nodes++;
    }
    if (cur != -1) {
        enum ggml_status st = flush(cur);
        if (st != GGML_STATUS_SUCCESS) { ggml_free(gc); return st; }
    }
    ggml_free(gc);
    if (g_tok == 1 || g_tok % 64 == 0)
        fprintf(stderr, "[xbox0] token=%lld gpu_matmuls=%lld cpu_nodes=%lld weights_on_gpu=%zu\n",
                g_tok, g_gpu_matmuls, g_cpu_nodes, g_moved.size());
    return GGML_STATUS_SUCCESS;
}

// ---- device/backend iface (default buft = D3D12 host; backend = dispatcher) ----
const char * dev_name(ggml_backend_dev_t)                 { return "XBOX0"; }
const char * dev_desc(ggml_backend_dev_t)                 { return "D3D12+CPU RPC worker device"; }
void dev_mem(ggml_backend_dev_t d, size_t * f, size_t * t){ ggml_backend_dev_memory(g_gpu_dev, f, t); }
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t)   { return GGML_BACKEND_DEVICE_TYPE_GPU; }
ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t)   { return g_host_buft; }
ggml_backend_t dev_init(ggml_backend_dev_t, const char *) { return &g_be; }
bool dev_supp_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == g_host_buft || b == g_wbuft; }
bool dev_supp_op(ggml_backend_dev_t, const ggml_tensor *) { return true; } // we dispatch internally
void dev_props(ggml_backend_dev_t d, struct ggml_backend_dev_props * p) {
    *p = {}; p->name = dev_name(d); p->description = dev_desc(d);
    p->type = GGML_BACKEND_DEVICE_TYPE_GPU; dev_mem(d, &p->memory_free, &p->memory_total);
}
const char * be_name(ggml_backend_t) { return "XBOX0"; }
void be_free(ggml_backend_t) {}
void be_sync(ggml_backend_t) { ggml_backend_synchronize(g_gpu); ggml_backend_synchronize(g_cpu); }

} // namespace

ggml_backend_dev_t worker_gpu_device_init(int cpu_threads, std::string & err) {
    if (!ggml_d3d12_register()) { err = "ggml_d3d12_register failed (no D3D12 device)"; return nullptr; }
    g_gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!g_gpu_dev) g_gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU); // Series S = unified-memory iGPU
    if (!g_gpu_dev) { err = "no GPU/iGPU device after D3D12 register"; return nullptr; }
    g_cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    g_gpu = ggml_backend_dev_init(g_gpu_dev, nullptr);
    g_cpu = ggml_backend_dev_init(g_cpu_dev, nullptr);
    if (!g_gpu || !g_cpu) { err = "backend init failed"; return nullptr; }
    ggml_backend_cpu_set_n_threads(g_cpu, cpu_threads);
    g_host_buft = ggml_backend_dev_buffer_type(g_gpu_dev);   // D3D12 host (default)
    g_wbuft     = ggml_d3d12_weights_buft();
    if (!g_host_buft || !g_wbuft) { err = "d3d12 buffer types unavailable"; return nullptr; }

    g_dev = {};
    g_dev.iface = { dev_name, dev_desc, dev_mem, dev_type, dev_props, dev_init,
                    dev_buft, /*host_buffer_type*/ nullptr, /*from_host_ptr*/ nullptr,
                    dev_supp_op, dev_supp_buft, /*offload_op*/ nullptr,
                    nullptr, nullptr, nullptr };
    g_dev.reg = g_gpu_dev->reg;

    g_be = {};
    g_be.guid = &g_guid;
    g_be.iface.get_name      = be_name;
    g_be.iface.free          = be_free;
    g_be.iface.synchronize   = be_sync;
    g_be.iface.graph_compute = worker_graph_compute;
    g_be.device = &g_dev;
    return &g_dev;
}
