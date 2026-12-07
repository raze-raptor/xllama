#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Decode speed of a running llama-server on three fixed prompts, with draft stats.

Start the server with and without speculation and compare the 'overall' lines:
  llama-server -m target.gguf --jinja -t 4
  llama-server -m target.gguf --jinja -t 4 --spec-type draft-simple -md draft.gguf --spec-draft-n-max 4
  spec-bench.py <label> [--url http://127.0.0.1:8080]
"""
import argparse
import json
import urllib.request

PROMPTS = [
    "Write a Python function that checks whether a string is a palindrome, with a docstring.",
    "Explain how a heat pump works in five sentences.",
    "List the planets of the solar system with one fact each.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    a = ap.parse_args()
    n = ms = 0
    for p in PROMPTS:
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": 160, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = json.load(urllib.request.urlopen(req, timeout=900))["timings"]
        n, ms = n + t["predicted_n"], ms + t["predicted_ms"]
        draft = {k: v for k, v in t.items() if "draft" in k}
        print(f"{t['predicted_per_second']:6.2f} tok/s {draft}")
    print(f"{a.label}: overall {1000 * n / ms:.2f} tok/s")


if __name__ == "__main__":
    main()
