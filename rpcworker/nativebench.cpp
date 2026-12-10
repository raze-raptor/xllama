// Native bench mode (rpcworker.cfg native_bench=<gguf file in LocalState>): runs llama.cpp directly on the
// console with the same ggml D3D12 backend the RPC worker uses, so backend changes can be measured without
// RPC and without touching the stock xllama package. No server is started in this mode.
//   native_ngl=99  native_ctx=4096  native_npredict=128  native_reps=3  threads=6
//   prompt: LocalState\native-prompt.txt (raw text, tokenized as-is); a per-run prefix line defeats reuse.
// Result: LocalState\native-bench.json (one object per run) + "[native]" lines in rpcworker.log.
#include <windows.h>
#include <psapi.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "xllama/ggml_d3d12.h"

namespace {
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
size_t peak_ws_mib() {
    PROCESS_MEMORY_COUNTERS pmc = {};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return pmc.PeakWorkingSetSize >> 20;
}
std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    int n = -llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, true, true);
    std::vector<llama_token> t(n);
    llama_tokenize(vocab, text.c_str(), (int) text.size(), t.data(), n, true, true);
    return t;
}
void log_phase(const char * phase) {
    xllama::D3d12PhaseStats s;
    if (xllama::ggml_d3d12_take_stats(&s)) fprintf(stderr, "%s", xllama::format_d3d12_phase(phase, s).c_str());
}
} // namespace

void run_native_bench(const std::wstring & dir, const std::string & gguf, int ngl, int n_ctx, int n_predict, int reps,
                      int threads) {
    const std::string sdir(dir.begin(), dir.end());
    std::ifstream pf(dir + L"\\native-prompt.txt");
    std::stringstream ps;
    ps << pf.rdbuf();
    const std::string prompt = ps.str().empty() ? std::string("Write a long story about a lighthouse keeper.") : ps.str();
    if (ngl > 0 && !xllama::ggml_d3d12_register()) fprintf(stderr, "[native] d3d12 register failed -> CPU only\n");
    llama_backend_init();
    const double t_load0 = now_ms();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file((sdir + "\\" + gguf).c_str(), mp);
    if (!model) { fprintf(stderr, "[native] model load failed: %s\n", gguf.c_str()); return; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 512;
    cp.n_threads = cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "[native] context init failed\n"); llama_model_free(model); return; }
    const double load_ms = now_ms() - t_load0;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    fprintf(stderr, "[native] loaded %s ngl=%d ctx=%d threads=%d load_ms=%.0f\n", gguf.c_str(), ngl, n_ctx, threads, load_ms);
    std::ofstream out(dir + L"\\native-bench.json", std::ios::trunc);
    out << "[";
    log_phase("load");
    for (int r = 0; r <= reps; ++r) {   // run 0 is the warmup
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler_reset(smpl);
        auto toks = tokenize(vocab, "Report number " + std::to_string(r) + ".\n" + prompt);
        const double t0 = now_ms();
        for (size_t i = 0; i < toks.size(); i += cp.n_batch) {
            const int n = (int) std::min<size_t>(cp.n_batch, toks.size() - i);
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n))) { fprintf(stderr, "[native] prefill decode failed\n"); return; }
        }
        llama_synchronize(ctx);
        const double t_pp = now_ms() - t0;
        log_phase("prefill");
        std::string text;
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        const double t1 = now_ms();
        for (int i = 0; i < n_predict; ++i) {
            char buf[128];
            const int nb = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
            if (nb > 0 && text.size() < 400) text.append(buf, nb);
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1))) { fprintf(stderr, "[native] decode failed\n"); return; }
            tok = llama_sampler_sample(smpl, ctx, -1);   // greedy; EOS ignored (fixed length)
        }
        const double t_tg = now_ms() - t1;
        log_phase("decode");
        for (auto & c : text) if (c == '"' || c == '\\' || (unsigned char) c < 0x20) c = ' ';
        char line[1024];
        snprintf(line, sizeof(line),
                 "%s{\"run\":%d,\"warmup\":%s,\"prompt_tokens\":%zu,\"prefill_ms\":%.1f,\"prefill_tps\":%.2f,"
                 "\"decode_tokens\":%d,\"decode_ms\":%.1f,\"decode_tps\":%.3f,\"load_ms\":%.0f,\"peak_ws_mib\":%zu,\"text\":\"%s\"}",
                 r ? "," : "", r, r ? "false" : "true", toks.size(), t_pp, toks.size() * 1000.0 / t_pp, n_predict, t_tg,
                 n_predict * 1000.0 / t_tg, load_ms, peak_ws_mib(), text.substr(0, 300).c_str());
        out << line;
        out.flush();
        fprintf(stderr, "[native] run=%d pp=%zu tok %.1f tok/s  tg=%d tok %.3f tok/s  ws_peak=%zu MiB\n", r, toks.size(),
                toks.size() * 1000.0 / t_pp, n_predict, n_predict * 1000.0 / t_tg, peak_ws_mib());
    }
    out << "]";
    out.close();
    std::ofstream(dir + L"\\native-bench.done") << "done";
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    fprintf(stderr, "[native] done\n");
}
