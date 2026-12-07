// Worker-side scheduler prototype (stage 2, CPU+CPU sim) for xbox-worker-design.md.
//
// Simulates the Xbox GPU with a second "backend" that computes on CPU but has a
// DISTINCT buffer type (SimGPU_W) and a supports_op that accepts MUL_MAT ONLY
// when the weight (src0) already lives in that buffer -- exactly the D3D12
// kWeightsBuft gate. The scheduler alone would therefore route every matmul to
// the CPU (weights arrive in the host/"RPC default" buffer). The worker fixes
// this by moving supported matmul weights into the SimGPU buffer once, caching
// the move, then running a ggml_backend_sched[simgpu, cpu] so unsupported ops
// fall back to CPU.
//
// Proves: (1) weight moved host->simgpu, (2) matmul runs on simgpu, (3) the
// unsupported op runs on cpu, (4) output == cpu-only, (5) peak memory, (6) the
// move happens once, not per token.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <map>
#include <vector>
#include <string>

// ---- globals wired up in setup() ----
static ggml_backend_t             g_cpu_backend = nullptr;
static ggml_backend_buffer_type_t g_cpu_buft    = nullptr;

static struct ggml_backend_buffer_type g_simgpu_buft;   // distinct identity, CPU-backed
static struct ggml_backend_device      g_simgpu_dev;
static struct ggml_backend             g_simgpu_backend;
static ggml_guid                       g_simgpu_guid = { 0x5,0x1,0x3,0x7, 0,0,0,0, 0,0,0,0, 0,0,0,0 };

static int g_repacks = 0;   // number of weight repacks performed (must end at 1)

// ---- SimGPU buffer type: reuse CPU alloc, re-tag buft pointer ----
static const char * simgpu_buft_name(ggml_backend_buffer_type_t)        { return "SimGPU_W"; }
static size_t simgpu_buft_align(ggml_backend_buffer_type_t)             { return g_cpu_buft->iface.get_alignment(g_cpu_buft); }
static size_t simgpu_buft_max(ggml_backend_buffer_type_t)              { return g_cpu_buft->iface.get_max_size ? g_cpu_buft->iface.get_max_size(g_cpu_buft) : SIZE_MAX; }
static size_t simgpu_buft_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * t) { return ggml_nbytes(t); }
static bool   simgpu_buft_is_host(ggml_backend_buffer_type_t)          { return true; }
static ggml_backend_buffer_t simgpu_buft_alloc(ggml_backend_buffer_type_t, size_t size) {
    ggml_backend_buffer_t buf = g_cpu_buft->iface.alloc_buffer(g_cpu_buft, size);
    if (buf) buf->buft = &g_simgpu_buft;   // re-tag so supports_buft routes it to SimGPU
    return buf;
}

// ---- SimGPU device: the gate ----
static const char * simgpu_dev_name(ggml_backend_dev_t)        { return "SimGPU"; }
static const char * simgpu_dev_desc(ggml_backend_dev_t)        { return "CPU-backed GPU simulator"; }
static void simgpu_dev_mem(ggml_backend_dev_t, size_t * f, size_t * t) { *f = *t = (size_t)2<<30; }
static enum ggml_backend_dev_type simgpu_dev_type(ggml_backend_dev_t)  { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static ggml_backend_buffer_type_t simgpu_dev_buft(ggml_backend_dev_t)  { return &g_simgpu_buft; }
static ggml_backend_t simgpu_dev_init(ggml_backend_dev_t, const char *) { return &g_simgpu_backend; }
static bool simgpu_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &g_simgpu_buft; }
static bool simgpu_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    // The D3D12 gate: a matmul is "GPU-able" only when its weight is in our buffer.
    if (op->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * w = op->src[0];
        return w && w->buffer && w->buffer->buft == &g_simgpu_buft;
    }
    return false; // everything else -> CPU fallback (norm, scale, etc.)
}
static void simgpu_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * p) {
    memset(p, 0, sizeof(*p));
    p->name = simgpu_dev_name(dev); p->description = simgpu_dev_desc(dev);
    p->type = GGML_BACKEND_DEVICE_TYPE_GPU; simgpu_dev_mem(dev, &p->memory_free, &p->memory_total);
}

// ---- SimGPU backend: compute delegates to CPU math ----
static const char * simgpu_be_name(ggml_backend_t) { return "SimGPU"; }
static void simgpu_be_free(ggml_backend_t) {}
static void simgpu_be_sync(ggml_backend_t) {}
static enum ggml_status simgpu_be_compute(ggml_backend_t, struct ggml_cgraph * g) {
    return g_cpu_backend->iface.graph_compute(g_cpu_backend, g); // tensors are host memory
}

static void setup() {
    g_cpu_backend = ggml_backend_cpu_init();
    g_cpu_buft    = ggml_backend_cpu_buffer_type();

    g_simgpu_dev = {};
    g_simgpu_dev.iface = {
        /*get_name*/ simgpu_dev_name, /*get_description*/ simgpu_dev_desc,
        /*get_memory*/ simgpu_dev_mem, /*get_type*/ simgpu_dev_type,
        /*get_props*/ simgpu_dev_props, /*init_backend*/ simgpu_dev_init,
        /*get_buffer_type*/ simgpu_dev_buft, /*get_host_buffer_type*/ nullptr,
        /*buffer_from_host_ptr*/ nullptr, /*supports_op*/ simgpu_dev_supports_op,
        /*supports_buft*/ simgpu_dev_supports_buft, /*offload_op*/ nullptr,
        /*event_new*/ nullptr, /*event_free*/ nullptr, /*event_synchronize*/ nullptr,
    };
    g_simgpu_dev.reg = ggml_backend_cpu_reg();
    g_simgpu_dev.context = nullptr;

    g_simgpu_buft = {};
    g_simgpu_buft.iface = {
        /*get_name*/ simgpu_buft_name, /*alloc_buffer*/ simgpu_buft_alloc,
        /*alloc_buffer_n*/ nullptr, /*get_alignment*/ simgpu_buft_align,
        /*get_max_size*/ simgpu_buft_max, /*get_alloc_size*/ simgpu_buft_alloc_size,
        /*get_alloc_size_n*/ nullptr, /*is_host*/ simgpu_buft_is_host,
    };
    g_simgpu_buft.device = &g_simgpu_dev;
    g_simgpu_buft.context = nullptr;

    g_simgpu_backend = {};
    g_simgpu_backend.guid = &g_simgpu_guid;
    g_simgpu_backend.iface.get_name      = simgpu_be_name;
    g_simgpu_backend.iface.free          = simgpu_be_free;
    g_simgpu_backend.iface.synchronize   = simgpu_be_sync;
    g_simgpu_backend.iface.graph_compute = simgpu_be_compute;
    g_simgpu_backend.device  = &g_simgpu_dev;
    g_simgpu_backend.context = nullptr;
}

// ---- the worker's weight re-placement (the novel piece) ----
struct WeightCache {
    ggml_context * ctx = nullptr;                       // metadata for gpu weights
    ggml_backend_buffer_t buf = nullptr;                // one SimGPU buffer
    std::map<ggml_tensor *, ggml_tensor *> moved;       // host weight -> simgpu weight
    bool init = false;
};

// Rewrite matmul weights that SimGPU could run, moving each into the SimGPU
// buffer exactly once (cached). Returns after rewriting node->src[0] pointers.
static void worker_place_weights(struct ggml_cgraph * g, WeightCache & c) {
    if (!c.init) {
        // First pass: find supported matmul weights currently in a host buffer.
        std::vector<ggml_tensor *> todo;
        for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
            ggml_tensor * n = ggml_graph_node(g, i);
            if (n->op != GGML_OP_MUL_MAT) continue;
            ggml_tensor * w = n->src[0];
            if (w && w->buffer && w->buffer->buft != &g_simgpu_buft) todo.push_back(w);
        }
        struct ggml_init_params ip = { ggml_tensor_overhead() * (todo.size() + 1), nullptr, true };
        c.ctx = ggml_init(ip);
        std::vector<ggml_tensor *> gpu;
        for (ggml_tensor * w : todo) {
            ggml_tensor * gw = ggml_dup_tensor(c.ctx, w);
            ggml_set_name(gw, (std::string(w->name) + ".simgpu").c_str());
            c.moved[w] = gw; gpu.push_back(gw);
        }
        c.buf = ggml_backend_alloc_ctx_tensors_from_buft(c.ctx, &g_simgpu_buft);
        for (size_t i = 0; i < todo.size(); i++) {
            ggml_backend_tensor_set(gpu[i], todo[i]->data, 0, ggml_nbytes(todo[i])); // the "repack"
            g_repacks++;
            printf("[worker] repack #%d: moved weight '%s' (%lld bytes) host -> SimGPU_W\n",
                   g_repacks, todo[i]->name, (long long)ggml_nbytes(todo[i]));
        }
        c.init = true;
    }
    // Every call (incl. first): point matmuls at the cached SimGPU weights.
    for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
        ggml_tensor * n = ggml_graph_node(g, i);
        if (n->op != GGML_OP_MUL_MAT) continue;
        auto it = c.moved.find(n->src[0]);
        if (it != c.moved.end()) n->src[0] = it->second;
    }
}

// ---- test harness ----
static const int K = 4, N = 3, M = 2;

// Build W [K,N] in the host (cpu) buffer and fill it. Persists across tokens.
static ggml_tensor * make_weight(ggml_context * ctx) {
    ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_set_name(W, "W");
    return W;
}

// Build one token's graph: out = scale( W @ x ). W reused; x fresh in host buffer.
struct Graph { ggml_context * ctx; ggml_cgraph * g; ggml_tensor * x; ggml_tensor * mm; ggml_tensor * out; };
static Graph build_graph(ggml_tensor * W) {
    struct ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M); ggml_set_name(x, "x");
    ggml_tensor * mm = ggml_mul_mat(ctx, W, x);  ggml_set_name(mm, "mm");   // SimGPU-able
    ggml_tensor * out = ggml_scale(ctx, mm, 2.0f); ggml_set_name(out, "out"); // CPU only
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    return { ctx, g, x, mm, out };
}

static long peak_rss_kb() {
    FILE * f = fopen("/proc/self/status", "r"); if (!f) return -1;
    char line[256]; long kb = -1;
    while (fgets(line, sizeof(line), f)) if (sscanf(line, "VmHWM: %ld kB", &kb) == 1) break;
    fclose(f); return kb;
}

int main() {
    setup();

    // Weights live in the host ("RPC default") buffer, filled once.
    struct ggml_init_params wp = { ggml_tensor_overhead()*2, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * W = make_weight(wctx);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, g_cpu_buft);
    float wdata[K*N]; for (int i=0;i<K*N;i++) wdata[i] = (float)(i+1)*0.5f;
    ggml_backend_tensor_set(W, wdata, 0, sizeof(wdata));
    printf("[setup] W in buffer type: %s (host side / RPC default)\n", ggml_backend_buffer_name(wbuf));

    // Scheduler over [SimGPU, CPU].
    ggml_backend_t backends[2] = { &g_simgpu_backend, g_cpu_backend };
    ggml_backend_buffer_type_t bufts[2] = { &g_simgpu_buft, g_cpu_buft };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 2048, false, false);

    WeightCache cache;
    float xdata[K*M]; for (int i=0;i<K*M;i++) xdata[i] = (float)(i+1);
    std::vector<float> last_out(N*M, 0);

    const int TOKENS = 5;
    for (int t = 0; t < TOKENS; t++) {
        Graph gr = build_graph(W);
        worker_place_weights(gr.g, cache);                 // move weight (once)
        ggml_backend_sched_reset(sched);
        ggml_backend_sched_alloc_graph(sched, gr.g);
        ggml_backend_tensor_set(gr.x, xdata, 0, sizeof(xdata));
        ggml_backend_sched_graph_compute(sched, gr.g);

        if (t == 0) {
            ggml_backend_t bmm  = ggml_backend_sched_get_tensor_backend(sched, gr.mm);
            ggml_backend_t bout = ggml_backend_sched_get_tensor_backend(sched, gr.out);
            printf("[sched] matmul 'mm'  ran on: %s\n", bmm  ? ggml_backend_name(bmm)  : "?");
            printf("[sched] scale  'out' ran on: %s\n", bout ? ggml_backend_name(bout) : "?");
            printf("[sched] n_splits=%d n_copies=%d\n",
                   ggml_backend_sched_get_n_splits(sched), ggml_backend_sched_get_n_copies(sched));
        }
        ggml_backend_tensor_get(gr.out, last_out.data(), 0, N*M*sizeof(float));
        ggml_free(gr.ctx);
    }

    // CPU-only reference (same graph, original host weight, cpu backend only).
    Graph cg = build_graph(W);
    ggml_backend_sched_t csched = ggml_backend_sched_new(&g_cpu_backend, &g_cpu_buft, 1, 2048, false, false);
    ggml_backend_sched_alloc_graph(csched, cg.g);
    ggml_backend_tensor_set(cg.x, xdata, 0, sizeof(xdata));
    ggml_backend_sched_graph_compute(csched, cg.g);
    std::vector<float> ref(N*M, 0);
    ggml_backend_tensor_get(cg.out, ref.data(), 0, N*M*sizeof(float));

    double maxdiff = 0; for (int i=0;i<N*M;i++) maxdiff = std::max(maxdiff, (double)std::fabs(last_out[i]-ref[i]));

    printf("\n==== RESULTS ====\n");
    printf("repacks performed over %d tokens: %d  (expect 1)\n", TOKENS, g_repacks);
    printf("output max |gpu+cpu - cpu_only| = %.3g  (expect 0)\n", maxdiff);
    printf("simgpu sched buffer bytes: %zu   cpu sched buffer bytes: %zu\n",
           ggml_backend_sched_get_buffer_size(sched, &g_simgpu_backend),
           ggml_backend_sched_get_buffer_size(sched, g_cpu_backend));
    printf("peak RSS: %ld kB\n", peak_rss_kb());
    printf("gpu+cpu out: "); for (float v: last_out) printf("%.1f ", v); printf("\n");
    printf("cpu_only out: "); for (float v: ref)      printf("%.1f ", v); printf("\n");

    bool pass = (g_repacks == 1) && (maxdiff == 0.0);
    printf("\n%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
