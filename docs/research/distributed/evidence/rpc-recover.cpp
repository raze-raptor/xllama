// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// One coordinator process survives an RPC worker loss and recovers.
// Needs llama.cpp built with patches/experimental/rpc-coordinator-survives-worker-loss.patch.
//
//   rpc-recover <model.gguf> <host:port> <n_tokens> <kill_after>
//
// 1. reference: greedy n_tokens on the local CPU (ngl 0)
// 2. split: all layers on the RPC worker; after kill_after tokens prints
//    "KILL" and waits for a line on stdin (the driver kills the worker),
//    then decodes until llama_decode fails; prints "LOST rc=<rc>"
// 3. frees context and model, prints "RESTART", waits for a line (driver
//    restarts the worker), reloads and decodes n_tokens again
// Prints one JSON line with the three token lists and the comparisons.
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static void wait_line(const char* tag) {
    std::printf("%s\n", tag);
    std::fflush(stdout);
    std::string line;
    std::getline(std::cin, line);
}

// Greedy decode. Returns tokens; *rc gets the first failing llama_decode code (0 if none).
static std::vector<llama_token> generate(const char* path, int ngl, int n, int kill_after,
                                         int* rc) {
    *rc = 0;
    std::vector<llama_token> out;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model* model = llama_model_load_from_file(path, mp);
    if (!model) {
        *rc = -100;
        return out;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const std::string prompt = "Explain in two sentences why the sky is blue.";
    std::vector<llama_token> toks(prompt.size() + 8);
    const int nt = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), toks.data(),
                                  (int)toks.size(), true, false);
    toks.resize(nt);
    llama_sampler* smpl = llama_sampler_init_greedy();
    llama_batch batch = llama_batch_get_one(toks.data(), (int)toks.size());
    llama_token tok = 0;
    for (int i = 0; i < n; i++) {
        const int r = llama_decode(ctx, batch);
        if (r != 0) {
            *rc = r;
            break;
        }
        tok = llama_sampler_sample(smpl, ctx, -1);
        out.push_back(tok);
        if (kill_after > 0 && (int)out.size() == kill_after) {
            wait_line("KILL");
        }
        batch = llama_batch_get_one(&tok, 1);
    }
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

static std::string list(const std::vector<llama_token>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) {
        s += (i ? "," : "") + std::to_string(v[i]);
    }
    return s + "]";
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s model host:port n_tokens kill_after\n", argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[3]);
    const int kill_after = std::atoi(argv[4]);
    llama_backend_init();
    ggml_backend_reg_t rpc = ggml_backend_reg_by_name("RPC");
    auto add = (ggml_backend_reg_t (*)(const char*))ggml_backend_reg_get_proc_address(
        rpc, "ggml_backend_rpc_add_server");
    ggml_backend_reg_t reg = add ? add(argv[2]) : nullptr;
    if (!reg) {
        std::fprintf(stderr, "cannot reach %s\n", argv[2]);
        return 1;
    }
    ggml_backend_register(reg);

    int rc_ref = 0, rc_lost = 0, rc_again = 0;
    const auto ref = generate(argv[1], 0, n, 0, &rc_ref);
    const auto lost = generate(argv[1], 99, n, kill_after, &rc_lost);
    std::printf("LOST rc=%d\n", rc_lost);
    wait_line("RESTART");
    const auto again = generate(argv[1], 99, n, 0, &rc_again);

    bool prefix = lost.size() <= ref.size();
    for (size_t i = 0; prefix && i < lost.size(); i++) {
        prefix = lost[i] == ref[i];
    }
    std::printf("{\"ref\":%s,\"lost\":%s,\"lost_rc\":%d,\"again\":%s,\"again_rc\":%d,"
                "\"lost_is_prefix_of_ref\":%s,\"again_equals_ref\":%s}\n",
                list(ref).c_str(), list(lost).c_str(), rc_lost, list(again).c_str(), rc_again,
                prefix ? "true" : "false", again == ref ? "true" : "false");
    llama_backend_free();
    return (rc_lost == -3 && prefix && again == ref) ? 0 : 1;
}
