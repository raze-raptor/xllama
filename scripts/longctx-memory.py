#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Context-memory calculator for long-context planning (theoretical estimate).

Prints per-token KV bytes and total context memory (KV + fixed recurrent or
sliding-window state) for each model shape at 64K..2M tokens and each KV type.
Weights are listed separately: they do not grow with context.

Shapes are transcribed from each model's published config.json and have NOT
been checked against a GGUF in this repo; `--self-test` only checks the
arithmetic. Verify a shape against the GGUF header before relying on a row.

  python3 scripts/longctx-memory.py              # markdown tables
  python3 scripts/longctx-memory.py --self-test
"""
import argparse
import sys

CTX = [64_000, 128_000, 256_000, 400_000, 800_000, 1_000_000, 2_000_000]
# Bytes per element: ggml block sizes (q8_0 34 B / 32, q4_0 18 B / 32).
KV_TYPES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}

# kind: "gqa" full attention -> 2 * layers * kv_heads * head_dim elements/token
#       "mla" latent cache   -> layers * (kv_lora_rank + rope_dim) elements/token
# fixed_mb: context-independent state (recurrent/SSM state, sliding-window KV) at f16/f32.
# native_k: trained or advertised native window, thousands of tokens.
MODELS = [
    # name, kind, attn_layers, kv_heads|latent, head_dim|rope, fixed_mb, weights_q4_gb, native_k
    ("Llama-3.1-8B (dense GQA)", "gqa", 32, 8, 128, 0, 4.9, 128),
    ("Qwen3-8B (dense GQA)", "gqa", 36, 8, 128, 0, 5.0, 128),
    ("Qwen3-4B (dense GQA)", "gqa", 36, 8, 128, 0, 2.5, 128),
    ("GLM-4.5-Air (dense-attn MoE)", "gqa", 46, 8, 128, 0, 68.0, 128),
    ("Gemma-3-4B (5:1 SWA-1024)", "gqa", 5, 4, 256, 120, 2.5, 128),
    ("LFM2-1.2B (conv + 6 GQA)", "gqa", 6, 8, 64, 1, 0.75, 32),
    ("Qwen3-Next-80B-A3B (3:1 DeltaNet)", "gqa", 12, 2, 256, 75, 45.0, 256),
    ("Qwen3.5-9B (3:1 DeltaNet)", "gqa", 8, 4, 256, 50, 5.5, 256),
    ("Granite-4.0-H-Tiny (Mamba2 + 4 GQA)", "gqa", 4, 8, 128, 60, 4.0, 128),
    ("Nemotron-3-Nano-30B-A3B (Mamba2 + 6 GQA)", "gqa", 6, 2, 128, 50, 18.0, 1000),
    ("DeepSeek-V3 (MLA)", "mla", 61, 512, 64, 0, 380.0, 128),
    ("Kimi-Linear-48B-A3B (3:1 KDA + MLA)", "mla", 7, 512, 64, 100, 28.0, 1000),
]


def kv_elems_per_token(kind, layers, a, b):
    return 2 * layers * a * b if kind == "gqa" else layers * (a + b)


def context_gib(model, ctx, kv_type):
    _, kind, layers, a, b, fixed_mb, _, _ = model
    kv = kv_elems_per_token(kind, layers, a, b) * KV_TYPES[kv_type] * ctx
    return (kv + fixed_mb * 2**20) / 2**30


def fmt_ctx(c):
    return f"{c // 1_000_000}M" if c % 1_000_000 == 0 else f"{c // 1000}K"


def tables():
    out = []
    for kv in KV_TYPES:
        out.append(f"\n### KV cache `{kv}` (GiB of context state, weights excluded)\n")
        out.append("| Model | KiB/token | native | " + " | ".join(fmt_ctx(c) for c in CTX) + " |")
        out.append("| --- | ---: | ---: | " + " | ".join("---:" for _ in CTX) + " |")
        for m in MODELS:
            per_tok = kv_elems_per_token(*m[1:5]) * KV_TYPES[kv] / 1024
            cells = " | ".join(f"{context_gib(m, c, kv):.1f}" for c in CTX)
            out.append(f"| {m[0]} | {per_tok:.1f} | {fmt_ctx(m[7] * 1000)} | {cells} |")
    out.append("\n### Weights at ~4.5 bits/parameter (GB, context-independent)\n")
    out.append("| Model | Weights |\n| --- | ---: |")
    out.extend(f"| {m[0]} | {m[6]:.1f} |" for m in MODELS)
    return "\n".join(out)


def self_test():
    llama = MODELS[0]
    # Llama-3.1-8B f16: 2*32*8*128*2 B = 128 KiB/token -> 1M tokens = 122.07 GiB.
    assert kv_elems_per_token(*llama[1:5]) * 2 == 131072
    assert abs(context_gib(llama, 1_000_000, "f16") - 122.0703125) < 1e-9
    # DeepSeek-V3 MLA: 61 * 576 elements * 2 B = 70272 B/token.
    assert kv_elems_per_token("mla", 61, 512, 64) * 2 == 70272
    assert abs(KV_TYPES["q4_0"] - 0.5625) < 1e-12
    print("self-test ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        sys.exit(0)
    print(tables())
