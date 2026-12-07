#!/usr/bin/env python3
"""Consolidate the measured Xbox+Bastion evidence into one distillation/training dataset.

Only [V] (measured) records go in. Output is JSONL, one self-contained example per line:
  {id, kind, model, quant, placement, context, task, reference, prediction, correct, metrics, source, label}

kinds:
  graded_qa            short Q with a checkable answer (chat requests)
  long_context_twohop  answer needs two facts far apart in a long document
  parity               greedy completion of the split vs a single-machine reference (teacher->student)

Usage:  python make-distill-dataset.py            # writes evidence/2026-12-07-capacity/distill-dataset.jsonl
        python make-distill-dataset.py --selftest  # run the built-in check only
"""
import json, sys
from pathlib import Path

EV = Path(__file__).resolve().parent.parent / "docs/research/distributed/evidence"
CAP = EV / "2026-12-07-capacity"
M1 = EV / "2026-12-07-xbox-rpc-worker"

# filename -> fixed metadata (model/quant/placement/context) for that run
META = {
    "q14-server-requests.jsonl": dict(model="Qwen3-14B", quant="Q3_K_S",
        placement="split: blocks 0-19 Bastion CPU, 20-39+output Xbox RPC0", context=2048, kind="graded_qa"),
    "spark32k-probe.jsonl": dict(model="Spark-X2.6-4B", quant="Q4_K_M",
        placement="split: blocks 0-17 Bastion CPU, 18-35+output Xbox RPC0", context=32768, kind="long_context_twohop"),
}
# the two-hop questions are fixed in rpc-longctx-probe.py; carry the required answer tokens as the label
TWOHOP_REF = {"cold": "rack K7; Leeds data hall, row 3", "reused_prefix": "rack K7; Leeds data hall, row 3"}


def records():
    rid = 0
    seen = set()  # dedup two-hop by run (an early wrong-template attempt left a duplicate "cold")
    for fname, meta in META.items():
        fp = CAP / fname
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if meta["kind"] == "graded_qa":
                ref, pred, ok = d["q"], d.get("answer", ""), bool(d.get("ok"))
                metrics = {"ttft_s": d.get("ttft_s"), "decode_tps": d.get("decode_tps")}
            else:  # long_context_twohop
                if d.get("run") in seen:
                    continue
                seen.add(d.get("run"))
                ref, pred, ok = TWOHOP_REF.get(d.get("run"), ""), d.get("answer", ""), bool(d.get("correct"))
                metrics = {"input_tokens": d.get("prompt_tokens"), "ttft_s": d.get("ttft_s"),
                           "decode_tps": d.get("decode_tps"), "run": d.get("run")}
            rid += 1
            yield dict(id=f"r{rid:03d}", kind=meta["kind"], model=meta["model"], quant=meta["quant"],
                       placement=meta["placement"], context=meta["context"], task=meta["kind"],
                       reference=ref, prediction=pred, correct=ok, metrics=metrics, source=fname, label="V")

    # parity: split completion vs single-machine reference (teacher -> student)
    ref_f, split_f = M1 / "ref-completion.txt", M1 / "split12-completion.txt"
    if ref_f.exists() and split_f.exists():
        ref_t, split_t = ref_f.read_text(encoding="utf-8").strip(), split_f.read_text(encoding="utf-8").strip()
        rid += 1
        yield dict(id=f"r{rid:03d}", kind="parity", model="Qwen2.5-0.5B", quant="Q8_0",
                   placement="split -ngl 12: blocks 0-12 Bastion, 13-23+output Xbox RPC0 (teacher = Bastion-only)",
                   context=128, task="greedy_completion", reference=ref_t, prediction=split_t,
                   correct=(ref_t == split_t),
                   metrics={"mean_kld": 5.34e-4, "max_kld": 5.48e-3, "top1_match": 0.9877, "ppl_ratio": 0.9986},
                   source="ref-completion.txt vs split12-completion.txt", label="V")


def selftest(recs):
    assert recs, "no records produced"
    need = {"id", "kind", "model", "reference", "prediction", "correct", "label"}
    for r in recs:
        assert need <= r.keys(), f"missing keys in {r.get('id')}"
        assert isinstance(r["correct"], bool), f"correct not bool in {r['id']}"
        assert r["label"] == "V", "only measured [V] records allowed"
    assert any(r["kind"] == "parity" for r in recs), "parity record missing"
    ids = [r["id"] for r in recs]
    assert len(ids) == len(set(ids)), "duplicate ids"


if __name__ == "__main__":
    recs = list(records())
    selftest(recs)
    if "--selftest" in sys.argv:
        print(f"selftest ok: {len(recs)} records")
        sys.exit(0)
    out = CAP / "distill-dataset.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    by_kind = {}
    for r in recs:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    print(f"wrote {out} : {len(recs)} records {by_kind}")
