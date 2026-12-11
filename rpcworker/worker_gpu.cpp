// Stage-2 GPU worker device. See worker_gpu.h.
//
// The RPC server (ggml-rpc.cpp) hands this device's backend a FULLY PRE-ALLOCATED
// graph (the client's scheduler already placed every tensor in the remote buffer,
// which is this device's default buffer type). So we cannot run a reallocating
// ggml_backend_sched; instead we:
//   1. copy each supported MUL_MAT weight into ggml_d3d12_weights_buft() once,
//      cached by the weight's stable data address (resident across tokens), then
//   2. dispatch runs of nodes to D3D12 (placed matmuls) or the CPU (everything else).
//
// Memory layout (0.1.0.7). On the Series S, D3D12 resources are capped at ~3.8 GiB
// in total (the device reports 3801 MiB; a 4031 MiB D3D12_Host resource fails with
// E_OUTOFMEMORY and a >= 4 GiB one removes the device), while D3D12 and plain RAM
// share the title's 5120 MiB limit. Keeping the RPC buffers (weights + KV +
// compute) in D3D12_Host and ALSO a packed copy in D3D12_Weights needs ~2x the
// weights in that 3.8 GiB pool. So:
//   - the RPC buffers live in plain RAM (VirtualAlloc, "XBOX0_RAM" buft),
//   - a GPU-runnable weight gets one D3D12_Weights copy, after which its source
//     pages are decommitted (restored from the GPU copy if the CPU ever needs it),
//   - matmul outputs are written to a bounded, reused D3D12_Host staging buffer
//     and copied back (the kernels can only write D3D12 memory). Activation
//     inputs are already staged by the backend (CPU q8 quantize into its scratch).

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "ggml.h"
#include "ggml-impl.h"       // full struct ggml_cgraph (nodes/n_nodes)
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "xllama/ggml_d3d12.h"

using xllama::ggml_d3d12_register;
using xllama::ggml_d3d12_weights_buft;

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <vector>

namespace {

ggml_backend_dev_t g_gpu_dev = nullptr, g_cpu_dev = nullptr;
ggml_backend_t     g_gpu = nullptr, g_cpu = nullptr;
ggml_backend_buffer_type_t g_host_buft = nullptr;   // D3D12_Host (output staging only)
ggml_backend_buffer_type_t g_wbuft     = nullptr;   // D3D12_Weights (packed copies)

struct ggml_backend_device g_dev;
struct ggml_backend        g_be;
ggml_guid g_guid = { 'X','B','O','X','0', 0,0,0, 0,0,0,0, 0,0,0,0 };

constexpr size_t PAGE = 4096;
size_t g_gpu_cap = 0;          // max bytes of packed weights (cfg gpu_weights_mb)
size_t g_gpu_bytes = 0;        // packed weight bytes held now
bool   g_gpu_full = false;     // a pack failed or hit the cap: stop trying until memory is freed

// One placed weight: source data address -> its GPU copy and the decommitted source pages.
struct Placed {
    ggml_tensor * gw = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_context * ctx = nullptr;
    size_t nbytes = 0;
    char * dlo = nullptr, * dhi = nullptr;   // decommitted [dlo, dhi), page aligned; empty if none
};
std::recursive_mutex g_mu;
std::map<char *, Placed> g_placed;
std::set<char *> g_refused;                   // D3D12 can't run it: never retry

bool g_opprof = false;    // cfg opprof=1: time CPU nodes one by one (profiling, slower)
std::map<std::string, double> g_opms;
bool g_moe = false;       // cfg moe=1: MUL_MAT_ID becomes per-expert matmuls; expert slices cached on the GPU
bool g_segment = false;   // cfg segment=1: elementwise ops join the GPU runs (#753)
long long g_seg_nodes = 0;
long long g_tok = 0, g_gpu_matmuls = 0, g_cpu_nodes = 0, g_repacks = 0, g_restores = 0;
size_t g_decommitted = 0;

// ---- GPU-copy bookkeeping ----
// restore_source: the source bytes are still wanted, so recommit and read them
// back from the GPU copy; false: they are about to be overwritten or freed.
void release_placed(std::map<char *, Placed>::iterator it, bool restore_source) {
    Placed & p = it->second;
    if (p.dhi > p.dlo) {
        VirtualAlloc(p.dlo, p.dhi - p.dlo, MEM_COMMIT, PAGE_READWRITE);
        if (restore_source) { ggml_backend_tensor_get(p.gw, p.dlo, p.dlo - it->first, p.dhi - p.dlo); g_restores++; }
        g_decommitted -= p.dhi - p.dlo;
    }
    g_gpu_bytes -= p.nbytes;
    ggml_backend_buffer_free(p.buf);
    ggml_free(p.ctx);
    g_placed.erase(it);
    g_gpu_full = false;
}
// Drop every GPU copy whose source overlaps [lo, hi).
void drop_range(char * lo, char * hi, bool restore_source) {
    auto it = g_placed.lower_bound(lo);
    if (it != g_placed.begin()) {
        auto pv = std::prev(it);
        if (pv->first + pv->second.nbytes > lo) it = pv;
    }
    while (it != g_placed.end() && it->first < hi) {
        auto nx = std::next(it);
        release_placed(it, restore_source);
        it = nx;
    }
    for (auto r = g_refused.lower_bound(lo); r != g_refused.end() && *r < hi;) r = g_refused.erase(r);
}

// ---- XBOX0_RAM buffer type: plain VirtualAlloc memory, is_host ----
struct RamBuf { char * base; size_t size; };
void ram_free(ggml_backend_buffer_t b) {
    std::lock_guard<std::recursive_mutex> l(g_mu);
    auto * r = (RamBuf *) b->context;
    drop_range(r->base, r->base + r->size, false);
    VirtualFree(r->base, 0, MEM_RELEASE);
    delete r;
}
void * ram_base(ggml_backend_buffer_t b) { return ((RamBuf *) b->context)->base; }
void ram_memset(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t off, size_t n) {
    std::lock_guard<std::recursive_mutex> l(g_mu);
    char * p = (char *) t->data + off;
    drop_range(p, p + n, true);
    memset(p, v, n);
}
void ram_set(ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t off, size_t n) {
    std::lock_guard<std::recursive_mutex> l(g_mu);
    char * p = (char *) t->data + off;
    drop_range(p, p + n, true);
    memcpy(p, d, n);
}
void ram_get(ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t off, size_t n) {
    std::lock_guard<std::recursive_mutex> l(g_mu);
    char * p = (char *) t->data + off;
    static int s_logged = 0;
    if (s_logged < 6) { s_logged++; fprintf(stderr, "[xbox0] get_tensor '%s' %p +%zu n=%zu\n", t->name, t->data, off, n); }
    drop_range(p, p + n, true);
    memcpy(d, p, n);
}
bool ram_cpy(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_buffer_is_host(src->buffer)) return false;
    std::lock_guard<std::recursive_mutex> l(g_mu);
    size_t n = ggml_nbytes(src);
    drop_range((char *) src->data, (char *) src->data + n, true);
    drop_range((char *) dst->data, (char *) dst->data + n, true);
    memcpy(dst->data, src->data, n);
    return true;
}
void ram_clear(ggml_backend_buffer_t b, uint8_t v) {
    std::lock_guard<std::recursive_mutex> l(g_mu);
    auto * r = (RamBuf *) b->context;
    drop_range(r->base, r->base + r->size, false);
    memset(r->base, v, r->size);
}
const ggml_backend_buffer_i kRamBufIface = {
    ram_free, ram_base, /*init_tensor*/ nullptr, ram_memset, ram_set, ram_get,
    /*set_tensor_2d*/ nullptr, /*get_tensor_2d*/ nullptr, ram_cpy, ram_clear, /*reset*/ nullptr,
};
const char * ram_name(ggml_backend_buffer_type_t) { return "XBOX0_RAM"; }
size_t g_kv_gpu_max = 0;   // cfg kv_gpu_max_mb: RPC buffers up to this size go to D3D12_Host (GPU-visible)
ggml_backend_buffer_t ram_alloc(ggml_backend_buffer_type_t bt, size_t size) {
    // KV cache and compute buffers in GPU-visible memory let D3D12 read them in
    // place (attention). The weights buffer stays in RAM: it is packed per tensor.
    if (g_kv_gpu_max && size > 0 && size <= g_kv_gpu_max && g_host_buft) {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(g_host_buft, size);
        if (b) { fprintf(stderr, "[xbox0] D3D12_Host RPC buffer %zu MiB\n", size >> 20); return b; }
        fprintf(stderr, "[xbox0] D3D12_Host RPC buffer %zu MiB failed -> XBOX0_RAM\n", size >> 20);
    }
    size = std::max<size_t>(size, PAGE);
    void * p = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) {
        fprintf(stderr, "[xbox0] XBOX0_RAM alloc %zu MiB failed err=%lu\n", size >> 20, GetLastError());
        return nullptr;
    }
    fprintf(stderr, "[xbox0] XBOX0_RAM buffer %zu MiB at %p\n", size >> 20, p);
    return ggml_backend_buffer_init(bt, kRamBufIface, new RamBuf{ (char *) p, size }, size);
}
size_t ram_align(ggml_backend_buffer_type_t) { return 256; }
bool   ram_is_host(ggml_backend_buffer_type_t) { return true; }
struct ggml_backend_buffer_type g_ram_buft = {
    { ram_name, ram_alloc, /*alloc_buffer_n*/ nullptr, ram_align, /*get_max_size*/ nullptr, /*get_alloc_size*/ nullptr, /*get_alloc_size_n*/ nullptr, ram_is_host },
    nullptr, nullptr };

// ---- weight placement ----
// Copy one supported matmul weight to D3D12_Weights (synchronous upload through
// the backend's staging ring), check D3D12 accepts the op, then decommit the
// interior pages of the source. Returns the GPU weight or nullptr (stays on CPU).
ggml_tensor * place_weight(ggml_tensor * node) {
    ggml_tensor * w = node->src[0];
    if (w && w->type == GGML_TYPE_BF16) { static int k = 0; if (k++ < 3) fprintf(stderr, "[xbox0] bf16 weight '%s' buf=%d view=%d\n", w->name, w->buffer && w->buffer->buft == &g_ram_buft, w->view_src != nullptr); }
    if (!w || !w->buffer || w->buffer->buft != &g_ram_buft || w->view_src) return nullptr;
    char * key = (char *) w->data;
    auto it = g_placed.find(key);
    if (it != g_placed.end()) return it->second.gw;
    if (g_gpu_full || g_refused.count(key)) return nullptr;
    const size_t n = ggml_nbytes(w);
    if (g_gpu_bytes + n > g_gpu_cap) { g_gpu_full = true; return nullptr; }

    struct ggml_init_params ip = { ggml_tensor_overhead() + 64, nullptr, true };
    ggml_context * c = ggml_init(ip);
    // BF16/F16 weights (e.g. per-head attention gates) have no D3D12 kernel: requantize to Q8_0
    // (near-lossless) so the node stays on the GPU instead of splitting the run.
    const bool rq = (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16) && w->ne[0] % 32 == 0 && ggml_is_contiguous(w);
    ggml_tensor * gw = rq ? ggml_new_tensor(c, GGML_TYPE_Q8_0, GGML_MAX_DIMS, w->ne) : ggml_dup_tensor(c, w);
    ggml_set_name(gw, w->name);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, g_wbuft);
    if (!b) { ggml_free(c); g_gpu_full = true; return nullptr; }          // D3D12 pool full
    ggml_tensor * saved = node->src[0];
    node->src[0] = gw;
    bool ok = ggml_backend_dev_supports_op(g_gpu_dev, node);
    node->src[0] = saved;
    if (rq) fprintf(stderr, "[xbox0] requant '%s' %s->q8_0 [%lld,%lld] supports=%d\n", w->name, ggml_type_name(w->type), (long long) w->ne[0], (long long) w->ne[1], (int) ok);
    if (!ok) { ggml_backend_buffer_free(b); ggml_free(c); g_refused.insert(key); return nullptr; }
    if (rq) {
        const int64_t ne0 = w->ne[0], nr = ggml_nrows(w);
        std::vector<float> f(ne0 * nr);
        for (int64_t r = 0; r < nr; r++) {
            const char * src = (const char *) w->data + r * w->nb[1];
            if (w->type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, f.data() + r * ne0, ne0);
            else                           ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, f.data() + r * ne0, ne0);
        }
        std::vector<char> q(ggml_nbytes(gw));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, nr, ne0, nullptr);
        ggml_backend_tensor_set(gw, q.data(), 0, q.size());
    } else
    ggml_backend_tensor_set(gw, w->data, 0, n);                          // upload; returns when copied

    Placed p{ gw, b, c, n };
    char * lo = (char *) (((uintptr_t) key + PAGE - 1) & ~(uintptr_t)(PAGE - 1));
    char * hi = (char *) (((uintptr_t) key + n) & ~(uintptr_t)(PAGE - 1));
    if (hi > lo && VirtualFree(lo, hi - lo, MEM_DECOMMIT)) { p.dlo = lo; p.dhi = hi; g_decommitted += hi - lo; }
    g_placed.emplace(key, p);
    g_gpu_bytes += n;
    g_repacks++;
    if (g_repacks <= 4 || g_repacks % 32 == 0)
        fprintf(stderr, "[xbox0] pack #%lld '%s' %zu B -> D3D12_Weights (gpu %zu MiB, source decommitted %zu MiB)\n",
                g_repacks, w->name, n, g_gpu_bytes >> 20, g_decommitted >> 20);
    return gw;
}

// ---- expert slices (cfg moe=1) ----
// One expert of a MUL_MAT_ID weight is a contiguous 2D slice. A slice moves to
// D3D12_Weights on first use while the weight cap allows, then its source pages
// are decommitted; every later use of that expert runs on the GPU. Others stay
// on the CPU. ponytail: first-come placement, no eviction; LRU if hit rate matters.
struct XSlice { ggml_tensor * gw; ggml_backend_buffer_t buf; ggml_context * ctx; };
std::map<char *, XSlice> g_xplaced;
std::set<char *> g_xrefused;
long long g_xhits = 0, g_xmiss = 0;
ggml_tensor * place_slice(ggml_tensor * w3, int64_t e, ggml_tensor * b2) {
    char * key = (char *) w3->data + e * w3->nb[2];
    auto it = g_xplaced.find(key);
    if (it != g_xplaced.end()) return it->second.gw;
    if (g_gpu_full || g_xrefused.count(key)) return nullptr;
    const size_t n = w3->nb[2];
    if (g_gpu_bytes + n > g_gpu_cap) { g_gpu_full = true; return nullptr; }
    struct ggml_init_params ip = { 3 * ggml_tensor_overhead() + 64, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * gw = ggml_new_tensor_2d(c, w3->type, w3->ne[0], w3->ne[1]);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, g_wbuft);
    if (!b) { ggml_free(c); g_gpu_full = true; return nullptr; }
    ggml_tensor * probe = ggml_mul_mat(c, gw, b2);   // shape check only (no data)
    if (!ggml_backend_dev_supports_op(g_gpu_dev, probe)) { ggml_backend_buffer_free(b); ggml_free(c); g_xrefused.insert(key); return nullptr; }
    ggml_backend_tensor_set(gw, key, 0, n);
    char * lo = (char *) (((uintptr_t) key + PAGE - 1) & ~(uintptr_t)(PAGE - 1));
    char * hi = (char *) (((uintptr_t) key + n) & ~(uintptr_t)(PAGE - 1));
    if (hi > lo && VirtualFree(lo, hi - lo, MEM_DECOMMIT)) g_decommitted += hi - lo;
    g_xplaced.emplace(key, XSlice{ gw, b, c });
    g_gpu_bytes += n;
    if (g_xplaced.size() <= 2 || g_xplaced.size() % 64 == 0)
        fprintf(stderr, "[xbox0] expert slice #%zu '%s'[%lld] -> D3D12_Weights (gpu %zu MiB)\n",
                g_xplaced.size(), w3->name, (long long) e, g_gpu_bytes >> 20);
    return gw;
}

// ---- output staging: one bounded, reused D3D12_Host buffer for GPU matmul outputs ----
ggml_backend_buffer_t g_stage = nullptr;
size_t g_stage_cap = 0;
bool stage_reserve(size_t need) {           // only called with no outputs pending in g_stage
    if (g_stage && g_stage_cap >= need) return true;
    if (g_stage) { ggml_backend_buffer_free(g_stage); g_stage = nullptr; g_stage_cap = 0; }
    size_t cap = std::max<size_t>(need, 64ull << 20);
    g_stage = ggml_backend_buft_alloc_buffer(g_host_buft, cap);
    if (!g_stage) { fprintf(stderr, "[xbox0] staging alloc %zu MiB failed\n", cap >> 20); return false; }
    g_stage_cap = cap;
    return true;
}

// Profiling: wall time per phase, averaged over each 64-graph log window.
static double prof_now() { static LARGE_INTEGER f = []{ LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER t; QueryPerformanceCounter(&t); return (double) t.QuadPart * 1000.0 / (double) f.QuadPart; }
static double p_gpu = 0, p_cpu = 0, p_setup = 0, p_total = 0, p_idle = 0, p_last_end = 0; static long long p_n = 0, p_gpu_runs = 0, p_cpu_runs = 0;
enum ggml_status worker_graph_compute(ggml_backend_t, struct ggml_cgraph * g) {
    std::lock_guard<std::recursive_mutex> l(g_mu);
    const double t0 = prof_now();
    const double idle0 = p_last_end > 0 ? t0 - p_last_end : 0;
    if (p_last_end > 0) p_idle += t0 - p_last_end;
    g_tok++;
    const double g0 = p_gpu, c0 = p_cpu; const long long r0 = p_gpu_runs + p_cpu_runs;
    const int N = ggml_graph_n_nodes(g);
    // 1) swap placed weights in (cached across tokens); remember the RPC-side source
    // A tensor any CPU op reads (anything but MUL_MAT src0) must keep its source pages.
    std::set<char *> cpu_read;
    for (int i = 0; i < N; i++) {
        ggml_tensor * n = ggml_graph_node(g, i);
        for (int j = 0; j < GGML_MAX_SRC && n->src[j]; j++)
            if ((n->op != GGML_OP_MUL_MAT && !(g_moe && n->op == GGML_OP_MUL_MAT_ID)) || j != 0) {
                ggml_tensor * s = n->src[j]->view_src ? n->src[j]->view_src : n->src[j];
                cpu_read.insert((char *) s->data);
            }
    }
    std::map<ggml_tensor *, ggml_tensor *> orig;
    for (int i = 0; i < N; i++) {
        ggml_tensor * n = ggml_graph_node(g, i);
        if (n->op != GGML_OP_MUL_MAT || !n->src[0] || cpu_read.count((char *) n->src[0]->data)) continue;
        ggml_tensor * gw = place_weight(n);
        if (gw) { orig[n] = n->src[0]; n->src[0] = gw; }
    }
    // 2) run consecutive same-backend nodes as one graph_compute. GPU nodes write
    //    into the staging buffer; results are copied home after their run.
    const size_t RUN_CAP = (size_t) N + (g_moe ? 8192 : 0);   // moe: one node per (token, expert) of a ubatch
    struct ggml_init_params ip = { ggml_graph_overhead_custom(RUN_CAP, false) + ggml_tensor_overhead(), nullptr, true };
    ggml_context * gc = ggml_init(ip);
    ggml_cgraph * run = ggml_new_graph_custom(gc, RUN_CAP, false);
    struct Out { ggml_tensor * t; void * data; ggml_backend_buffer_t buf; size_t off, n; };
    std::vector<Out> outs;
    // #753 segment: a GPU node can read another GPU node of the same run through a
    // view (reshape of q before q_norm). The view still points at the RPC-side bytes,
    // which are stale until restore_outs copies the staged output home, so point it
    // at the staged copy for the length of the run.
    struct Fix { ggml_tensor * t; void * data; ggml_backend_buffer_t buf; };
    std::vector<Fix> fixes;
    auto redirect_srcs = [&](ggml_tensor * n) {
        if (outs.empty()) return;
        char * sb = (char *) ggml_backend_buffer_get_base(g_stage);
        for (int j = 0; j < GGML_MAX_SRC && n->src[j]; j++) {
            ggml_tensor * s = n->src[j];
            if (s->buffer == g_stage) continue;
            for (auto & o : outs) {
                char * lo = (char *) o.data;
                if ((char *) s->data >= lo && (char *) s->data + ggml_nbytes(s) <= lo + o.n) {
                    fixes.push_back({ s, s->data, s->buffer });
                    s->data = sb + o.off + ((char *) s->data - lo);
                    s->buffer = g_stage;
                    break;
                }
            }
        }
    };
    auto undo_fixes = [&]() {
        for (auto it = fixes.rbegin(); it != fixes.rend(); ++it) { it->t->data = it->data; it->t->buffer = it->buf; }
        fixes.clear();
    };
    size_t used = 0;
    int cur = -1;
    auto restore_outs = [&](bool copy) {
        undo_fixes();
        if (outs.empty()) return;
        char * sb = (char *) ggml_backend_buffer_get_base(g_stage);
        for (auto & o : outs) {
            if (copy) memcpy(o.data, sb + o.off, o.n);
            o.t->data = o.data; o.t->buffer = o.buf;
        }
        outs.clear(); used = 0;
    };
    auto flush = [&]() -> enum ggml_status {
        enum ggml_status st = GGML_STATUS_SUCCESS;
        const double tf = prof_now();
        if (run->n_nodes && cur == 0 && g_opprof) {   // profiling only: one CPU node at a time, timed by op
            for (int k = 0; k < run->n_nodes && st == GGML_STATUS_SUCCESS; k++) {
                ggml_cgraph v = ggml_graph_view(run, k, k + 1);
                const double tk = prof_now();
                st = ggml_backend_graph_compute(g_cpu, &v);
                g_opms[ggml_op_desc(run->nodes[k])] += prof_now() - tk;
            }
        } else if (run->n_nodes) st = ggml_backend_graph_compute(cur == 1 ? g_gpu : g_cpu, run);
        restore_outs(st == GGML_STATUS_SUCCESS);
        if (run->n_nodes) { if (cur == 1) { p_gpu += prof_now() - tf; p_gpu_runs++; } else { p_cpu += prof_now() - tf; p_cpu_runs++; } }
        run->n_nodes = 0; run->n_leafs = 0;
        return st;
    };
    enum ggml_status st = GGML_STATUS_SUCCESS;
    p_setup += prof_now() - t0;
    auto emit = [&](ggml_tensor * n, int b) -> bool {
            // An output already in GPU-visible memory (kv_gpu_max_mb) is written in place: no staging, no copy back.
            const bool inplace = b == 1 && n->buffer && ggml_backend_buffer_get_type(n->buffer) == g_host_buft;
            const size_t nb = inplace ? 0 : (ggml_nbytes(n) + 255) & ~size_t(255);
            if (cur != -1 && (b != cur || (b == 1 && nb > 0 && used > 0 && used + nb > g_stage_cap))) st = flush();
            if (st != GGML_STATUS_SUCCESS) return false;
            cur = b;
            if (b == 1 && inplace) {
                redirect_srcs(n);
                g_gpu_matmuls++;
            } else if (b == 1) {
                if (!stage_reserve(used + nb)) { st = GGML_STATUS_ALLOC_FAILED; return false; }
                redirect_srcs(n);
                outs.push_back({ n, n->data, n->buffer, used, ggml_nbytes(n) });
                n->data = (char *) ggml_backend_buffer_get_base(g_stage) + used;
                n->buffer = g_stage;
                used += nb;
                g_gpu_matmuls++;
            } else {
                g_cpu_nodes++;
                static std::map<std::string, int> ops; static long long seen = 0;
                if (seen < 20000 && n->ne[1] * n->ne[2] <= 64 && g_tok > 200) {   // decode-sized nodes after warm-up   // one-time histogram of CPU-side ops (what splits GPU runs)
                    { char k[256]; snprintf(k, sizeof k, "%s a=%s[%lld,%lld,%lld] b=%s[%lld,%lld,%lld] cont=%d,%d", ggml_op_desc(n),
      n->src[0] ? ggml_type_name(n->src[0]->type) : "-", n->src[0] ? (long long) n->src[0]->ne[0] : 0, n->src[0] ? (long long) n->src[0]->ne[1] : 0, n->src[0] ? (long long) n->src[0]->ne[2] : 0,
      n->src[1] ? ggml_type_name(n->src[1]->type) : "-", n->src[1] ? (long long) n->src[1]->ne[0] : 0, n->src[1] ? (long long) n->src[1]->ne[1] : 0, n->src[1] ? (long long) n->src[1]->ne[2] : 0,
      n->src[0] ? (int) ggml_is_contiguous(n->src[0]) : -1, n->src[1] ? (int) ggml_is_contiguous(n->src[1]) : -1);
  ops[k]++; }
                    if (++seen == 20000) { for (auto & kv : ops) fprintf(stderr, "[xbox0] cpu op %s x%d\n", kv.first.c_str(), kv.second); }
                }
            }
            run->nodes[run->n_nodes++] = n;
            return true;
    };
    // cfg moe=1: MUL_MAT_ID -> one 2D MUL_MAT per (token, selected expert), writing
    // straight into the right slice of the output. The expert ids are read on the
    // CPU, so whatever produced them is flushed first.
    std::vector<ggml_context *> xctx;
    auto moe_expand = [&](ggml_tensor * n) -> bool {
        if (cur != -1) { st = flush(); cur = -1; if (st != GGML_STATUS_SUCCESS) return false; }
        ggml_tensor * w3 = n->src[0], * bt = n->src[1], * ids = n->src[2];
        const int64_t K = ids->ne[0], T = ids->ne[1];
        struct ggml_init_params ip = { (size_t) (3 * K * T + 8) * ggml_tensor_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip); xctx.push_back(c);
        std::vector<std::pair<ggml_tensor *, int>> nodes;
        for (int64_t t = 0; t < T; t++) for (int64_t k = 0; k < K; k++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + k * ids->nb[0] + t * ids->nb[1]);
            if (T == 1 && getenv("XBOX0_MOE_TRACE")) {   // routing trace in the log: decode tokens only
                static long long tn = 0;
                if (tn++ < 400000) fprintf(stderr, "[rt] %s %d\n", w3->name, e);
            }
            ggml_tensor * bv = ggml_view_2d(c, bt, bt->ne[0], 1, bt->nb[1], (k % bt->ne[1]) * bt->nb[1] + t * bt->nb[2]);
            {   // views made here skip ggml_backend_view_init; RPC-side views may carry no buffer either
                ggml_tensor * own = bt; while (!own->buffer && own->view_src) own = own->view_src;
                bv->buffer = own->buffer;
                static bool said = false;
                if (!said) { said = true; fprintf(stderr, "[xbox0] moe b '%s' buffer=%p host=%d view_src=%p\n", bt->name,
                    (void *) bv->buffer, bv->buffer ? (int) ggml_backend_buffer_is_host(bv->buffer) : -1, (void *) bt->view_src); }
            }
            ggml_tensor * gw = place_slice(w3, e, bv);
            ggml_tensor * wv = gw ? gw : ggml_view_2d(c, w3, w3->ne[0], w3->ne[1], w3->nb[1], e * w3->nb[2]);
            if (!gw) wv->buffer = w3->buffer;
            ggml_tensor * o = ggml_mul_mat(c, wv, bv);
            o->data = (char *) n->data + k * n->nb[1] + t * n->nb[2];
            o->buffer = n->buffer;
            o->flags |= GGML_TENSOR_FLAG_COMPUTE;   // hand-built node: backends skip nodes without it
            nodes.push_back({ o, gw ? 1 : 0 });
            if (gw) g_xhits++; else g_xmiss++;
        }
        // debug (cfg moe_check=1): first single-token op, compare with the CPU MUL_MAT_ID.
        // Only with gpu_weights_mb low enough that no slice is placed: the CPU reference
        // reads every expert, and placed slices have their source pages decommitted.
        static int checked = 0;
        std::vector<float> ref;
        const bool chk = !checked && T == 1 && getenv("XBOX0_MOE_CHECK") && n->type == GGML_TYPE_F32;
        if (chk) {
            ggml_cgraph one = ggml_graph_view(g, 0, 0); (void) one;
            struct ggml_init_params ip2 = { ggml_graph_overhead_custom(1, false), nullptr, true };
            ggml_context * c2 = ggml_init(ip2); ggml_cgraph * g1 = ggml_new_graph_custom(c2, 1, false);
            g1->nodes[g1->n_nodes++] = n;
            ggml_backend_graph_compute(g_cpu, g1); ggml_free(c2);
            ref.assign((float *) n->data, (float *) n->data + ggml_nelements(n));
            memset(n->data, 0, ggml_nbytes(n));
        }
        std::stable_sort(nodes.begin(), nodes.end(), [](auto & x, auto & y) { return x.second > y.second; });
        for (auto & p : nodes) {
            if ((size_t) run->n_nodes >= RUN_CAP) { st = flush(); cur = -1; if (st != GGML_STATUS_SUCCESS) return false; }
            if (!emit(p.first, p.second)) return false;
        }
        if (chk) fprintf(stderr, "[xbox0] moe_check pre-flush cur=%d run_nodes=%d node0 op=%s data=%p n.data=%p src0.data=%p w3.data=%p\n",
                         cur, run->n_nodes, run->n_nodes ? ggml_op_name(run->nodes[0]->op) : "-", run->n_nodes ? run->nodes[0]->data : nullptr,
                         n->data, run->n_nodes ? run->nodes[0]->src[0]->data : nullptr, w3->data);
        if (cur != -1) { st = flush(); cur = -1; }   // land every slice before anything reads n
        if (chk) fprintf(stderr, "[xbox0] moe_check post-flush st=%d y0=%g\n", (int) st, ((float *) n->data)[0]);
        if (chk) {
            checked = 1; double md = 0; const float * y = (const float *) n->data;
            for (size_t i = 0; i < ref.size(); i++) md = std::max(md, (double) fabsf(y[i] - ref[i]));
            fprintf(stderr, "[xbox0] moe_check '%s' K=%lld ne=%lld,%lld,%lld b=%lld,%lld,%lld ids0=%d maxdiff=%g ref0=%g got0=%g\n",
                    n->name, (long long) K, (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2],
                    (long long) bt->ne[0], (long long) bt->ne[1], (long long) bt->ne[2],
                    *(const int32_t *) ids->data, md, ref[0], y[0]);
        }
        return st == GGML_STATUS_SUCCESS;
    };
    for (int i = 0; i < N && st == GGML_STATUS_SUCCESS; i++) {
        ggml_tensor * n = ggml_graph_node(g, i);
        if (ggml_is_empty(n) || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW ||
            n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) continue;   // no compute: never split a run
        if (g_moe && n->op == GGML_OP_MUL_MAT_ID && n->src[2] && n->src[2]->type == GGML_TYPE_I32) { if (!moe_expand(n)) break; continue; }
        int b = 0;
        auto o = orig.find(n);
        if (o != orig.end()) {
            if (ggml_backend_dev_supports_op(g_gpu_dev, n)) b = 1;
            else {   // placed, but D3D12 refuses this shape: bring the source back, run on CPU
                ggml_tensor * src = o->second;
                auto it = g_placed.find((char *) src->data);
                if (it != g_placed.end()) release_placed(it, true);
                g_refused.insert((char *) src->data);
                n->src[0] = src;
                fprintf(stderr, "[xbox0] D3D12 refused placed '%s' at this shape -> source restored, CPU\n", src->name);
            }
        } else if (g_segment && (n->op == GGML_OP_RMS_NORM || n->op == GGML_OP_MUL || n->op == GGML_OP_ADD ||
                                 n->op == GGML_OP_GLU || n->op == GGML_OP_UNARY || n->op == GGML_OP_ROPE || n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_SET_ROWS) &&
                   ggml_backend_dev_supports_op(g_gpu_dev, n)) {
            b = 1;
            g_seg_nodes++;
        }
        if (!emit(n, b)) break;
    }
    if (st == GGML_STATUS_SUCCESS && cur != -1) st = flush();
    restore_outs(false);   // error path: never leave a tensor pointing at staging
    // The RPC server caches graphs (GRAPH_RECOMPUTE re-runs these same tensors):
    // put every swapped weight back so the next run starts from the RPC-side source.
    for (auto & kv : orig) kv.first->src[0] = kv.second;
    ggml_free(gc);
    for (auto * c : xctx) ggml_free(c);
    p_last_end = prof_now(); p_total += p_last_end - t0; p_n++;
    if (p_last_end - t0 > 100.0 || idle0 > 300.0)   // slow graph (prefill, batch): where did it go?
        fprintf(stderr, "[xbox0] slow graph at=%.0f idle_before=%.1f nodes=%d ms=%.1f gpu=%.1f cpu=%.1f runs=%lld\n", t0, idle0, N, p_last_end - t0,
                p_gpu - g0, p_cpu - c0, p_gpu_runs + p_cpu_runs - r0);
    if (g_tok % 64 == 0) {
        fprintf(stderr, "[xbox0] prof graphs=%lld ms/graph: total=%.1f gpu=%.1f cpu=%.1f setup=%.1f other=%.1f idle_between=%.1f gpu_runs=%.1f cpu_runs=%.1f\n",
                p_n, p_total / p_n, p_gpu / p_n, p_cpu / p_n, p_setup / p_n, (p_total - p_gpu - p_cpu - p_setup) / p_n,
                p_idle / p_n, (double) p_gpu_runs / p_n, (double) p_cpu_runs / p_n);
        {   // backend phase counters (and per-dispatch GPU times with d3d12-dispatch-timing.txt)
            xllama::D3d12PhaseStats ps;
            if (xllama::ggml_d3d12_take_stats(&ps)) {
                fprintf(stderr, "%s\n", xllama::format_d3d12_phase("w64", ps).c_str());
                if (!ps.dispatch.sorted().empty())
                    fprintf(stderr, "%s\n", xllama::format_d3d12_dispatch_profile("w64", ps.dispatch).c_str());
            }
        }
        if (g_opprof) {
            std::string line = "[xbox0] cpu ms/graph by op:";
            for (auto & kv : g_opms) { char b[64]; snprintf(b, sizeof b, " %s=%.2f", kv.first.c_str(), kv.second / p_n); line += b; }
            fprintf(stderr, "%s\n", line.c_str());
            g_opms.clear();
        }
        p_gpu = p_cpu = p_setup = p_total = p_idle = 0; p_n = p_gpu_runs = p_cpu_runs = 0;
    }
    if (g_tok == 1 || g_tok % 64 == 0)
        fprintf(stderr, "[xbox0] moe slices=%zu hits=%lld miss=%lld\n", g_xplaced.size(), g_xhits, g_xmiss);
        fprintf(stderr, "[xbox0] seg_nodes=%lld token=%lld gpu_matmuls=%lld cpu_nodes=%lld weights_on_gpu=%zu gpu_mib=%zu decommitted_mib=%zu restores=%lld\n",
                g_seg_nodes, g_tok, g_gpu_matmuls, g_cpu_nodes, g_placed.size(), g_gpu_bytes >> 20, g_decommitted >> 20, g_restores);
    return st;
}

// ---- device/backend iface (default buft = XBOX0_RAM; backend = dispatcher) ----
const char * dev_name(ggml_backend_dev_t)                 { return "XBOX0"; }
const char * dev_desc(ggml_backend_dev_t)                 { return "D3D12+CPU RPC worker device"; }
void dev_mem(ggml_backend_dev_t d, size_t * f, size_t * t){ ggml_backend_dev_memory(g_gpu_dev, f, t); }
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t)   { return GGML_BACKEND_DEVICE_TYPE_GPU; }
ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t)   { return &g_ram_buft; }
ggml_backend_t dev_init(ggml_backend_dev_t, const char *) { return &g_be; }
bool dev_supp_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &g_ram_buft || b == g_wbuft; }
bool dev_supp_op(ggml_backend_dev_t, const ggml_tensor *) { return true; } // we dispatch internally
void dev_props(ggml_backend_dev_t d, struct ggml_backend_dev_props * p) {
    *p = {}; p->name = dev_name(d); p->description = dev_desc(d);
    p->type = GGML_BACKEND_DEVICE_TYPE_GPU; dev_mem(d, &p->memory_free, &p->memory_total);
}
const char * be_name(ggml_backend_t) { return "XBOX0"; }
void be_free(ggml_backend_t) {}
void be_sync(ggml_backend_t) { ggml_backend_synchronize(g_gpu); ggml_backend_synchronize(g_cpu); }

} // namespace

ggml_backend_dev_t worker_gpu_device_init(int cpu_threads, size_t gpu_weights_mb, std::string & err) {
    if (!ggml_d3d12_register()) { err = "ggml_d3d12_register failed (no D3D12 device)"; return nullptr; }
    g_gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!g_gpu_dev) g_gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU); // Series S = unified-memory iGPU
    if (!g_gpu_dev) { err = "no GPU/iGPU device after D3D12 register"; return nullptr; }
    g_cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    g_gpu = ggml_backend_dev_init(g_gpu_dev, nullptr);
    g_cpu = ggml_backend_dev_init(g_cpu_dev, nullptr);
    if (!g_gpu || !g_cpu) { err = "backend init failed"; return nullptr; }
    ggml_backend_cpu_set_n_threads(g_cpu, cpu_threads);
    // CPU runs between GPU runs are many small graphs (~77 per token on LFM2-350M). Without an attached
    // threadpool ggml-cpu creates and joins cpu_threads-1 threads on every graph_compute call; one persistent
    // pool removes that cost. rpcworker.cfg cpu_threadpool=0 restores the old per-call behaviour.
    {
        const char * tp_env = getenv("XBOX0_CPU_THREADPOOL");
        if (!tp_env || strcmp(tp_env, "0") != 0) {
            struct ggml_threadpool_params tpp = ggml_threadpool_params_default(cpu_threads);
            static ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
            if (tp) ggml_backend_cpu_set_threadpool(g_cpu, tp);
            fprintf(stderr, "[xbox0] cpu threadpool: %s (%d threads)\n", tp ? "persistent" : "FAILED, per-call", cpu_threads);
        } else {
            fprintf(stderr, "[xbox0] cpu threadpool: per-call (cpu_threadpool=0)\n");
        }
    }
    g_host_buft = ggml_backend_dev_buffer_type(g_gpu_dev);   // D3D12_Host (output staging)
    g_wbuft     = ggml_d3d12_weights_buft();
    if (!g_host_buft || !g_wbuft) { err = "d3d12 buffer types unavailable"; return nullptr; }
    g_gpu_cap = gpu_weights_mb << 20;
    { const char * e = getenv("XBOX0_SEGMENT"); g_segment = e && strcmp(e, "1") == 0; }
    { const char * e = getenv("XBOX0_MOE"); g_moe = e && strcmp(e, "1") == 0; }
    fprintf(stderr, "[xbox0] moe expert cache: %s\n", g_moe ? "on" : "off");
    { const char * e = getenv("XBOX0_OPPROF"); g_opprof = e && strcmp(e, "1") == 0; }
    { const char * e = getenv("XBOX0_KV_GPU_MAX_MB"); g_kv_gpu_max = e && *e ? (size_t) strtoull(e, nullptr, 10) << 20 : 0; }
    fprintf(stderr, "[xbox0] kv_gpu_max_mb=%zu\n", g_kv_gpu_max >> 20);
    fprintf(stderr, "[xbox0] segment routing: %s\n", g_segment ? "on (needs d3d12-segment.txt=1)" : "off");

    g_dev = {};
    g_dev.iface = { dev_name, dev_desc, dev_mem, dev_type, dev_props, dev_init,
                    dev_buft, /*host_buffer_type*/ nullptr, /*from_host_ptr*/ nullptr,
                    dev_supp_op, dev_supp_buft, /*offload_op*/ nullptr,
                    nullptr, nullptr, nullptr };
    g_dev.reg = g_gpu_dev->reg;
    g_ram_buft.device = &g_dev;

    g_be = {};
    g_be.guid = &g_guid;
    g_be.iface.get_name      = be_name;
    g_be.iface.free          = be_free;
    g_be.iface.synchronize   = be_sync;
    g_be.iface.graph_compute = worker_graph_compute;
    g_be.device = &g_dev;
    fprintf(stderr, "[xbox0] RPC buffers in XBOX0_RAM; packed weights capped at %zu MiB of D3D12\n", gpu_weights_mb);
    return &g_dev;
}

ggml_backend_buffer_type_t worker_gpu_host_buft()    { return g_host_buft; }
ggml_backend_buffer_type_t worker_gpu_weights_buft() { return g_wbuft; }
