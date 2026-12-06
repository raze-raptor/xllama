#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Join llama-bench CSVs with monitor CSVs: tok/s, mean package W, max C, tokens per joule.

  bench-summary.py <bench-dir>...   (one dir per label; compare RAM configs side by side)
"""
import csv
import sys
from pathlib import Path


def monitor_stats(path):
    """(mean watts or None, max temp C or None) over the run."""
    if not path.exists():
        return None, None
    rows = list(csv.DictReader(path.open()))
    w = [float(r["pkg_w"]) for r in rows if r["pkg_w"]]
    t = [int(r["temp_c"]) for r in rows if r["temp_c"] not in ("", "0")]
    return (sum(w) / len(w) if w else None), (max(t) if t else None)


def rows(d):
    for run in sorted(d.glob("run-*.csv")):
        tag = run.name[4:-4]
        watts, temp = monitor_stats(d / f"mon-{tag}.csv")
        for r in csv.DictReader(run.open()):
            test = f"pp{r['n_prompt']}" if r["n_prompt"] != "0" else f"tg{r['n_gen']}"
            ts = float(r["avg_ts"])
            # Package watts cover the whole SoC, so tok/J is per-system, not per-backend.
            tpj = ts / watts if watts and test.startswith("tg") else None
            yield d.name, tag, test, ts, watts, temp, tpj


def fmt(v, spec):
    width = int(spec.split(".")[0].rstrip("df"))
    return format(v, spec) if v is not None else "-".rjust(width)


def main(dirs):
    print(f"{'label':16} {'run':44} {'test':7} {'tok/s':>8} {'W':>6} {'maxC':>5} {'tok/J':>6}")
    for d in dirs:
        for label, tag, test, ts, w, t, tpj in rows(Path(d)):
            print(f"{label:16} {tag:44} {test:7} {ts:8.2f} {fmt(w, '6.1f')} "
                  f"{fmt(t, '5d')} {fmt(tpj, '6.2f')}")


if __name__ == "__main__":
    assert fmt(None, "6.1f") == "     -" and fmt(3, "5d") == "    3"
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
