#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""List trending GGUF repos on Hugging Face whose smallest Q4 file fits a RAM budget.

Discovery aid only: trending is popularity, not quality. Read the model card and
independent evals before ranking anything.

  python3 model-scout.py --budget-gb 5 --limit 40
"""
import argparse
import json
import re
import urllib.request

API = "https://huggingface.co/api/models"
SIDE = ("mmproj", "mtp", "draft", "dflash")  # projector and speculative heads, not models
Q4 = re.compile(r"(?i)(q4_k_m|q4_0|iq4_xs|q4_k_s)\.gguf$")


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def q4_size(repo):
    """(size, path) of the smallest Q4-family file, or (None, ""). Shards are skipped.

    Encoders and other side files can still match, so the path is printed for a human to judge.
    """
    tree = get(f"{API}/{repo}/tree/main?recursive=1")
    return min(((f["size"], f["path"]) for f in tree if wanted(f)), default=(None, ""))


def wanted(f):
    p = f["path"].lower()
    return f.get("type") == "file" and Q4.search(p) and not any(k in p for k in SIDE) and "-of-0" not in p


def fits(size, budget_gb):
    return size is not None and size <= budget_gb * 1024**3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-gb", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--sort", default="trendingScore", choices=["trendingScore", "downloads", "likes"])
    a = ap.parse_args()
    repos = get(f"{API}?filter=gguf&sort={a.sort}&direction=-1&limit={a.limit}")
    for m in repos:
        try:
            s, path = q4_size(m["id"])
        except Exception as e:  # one bad repo must not stop the scan
            print(f"skip {m['id']}: {e}")
            continue
        mark = "fits" if fits(s, a.budget_gb) else "----"
        gb = f"{s / 1024**3:5.2f}" if s else "  n/a"
        print(f"{mark} {gb} GiB  {m['id']}  {path}")


if __name__ == "__main__":
    assert fits(4 * 1024**3, 5) and not fits(6 * 1024**3, 5) and not fits(None, 5)
    assert not wanted({"type": "file", "path": "mmproj-Q4_0.gguf"})
    assert not wanted({"type": "file", "path": "MTP/mtp-X-Q4_0.gguf"})
    assert Q4.search("x-Q4_K_M.gguf") and not Q4.search("x-Q8_0.gguf")
    main()
