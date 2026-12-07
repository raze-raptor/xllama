#!/usr/bin/env python3
"""Cache-persistence test for a (possibly RPC-split) llama-server.
Two phases, with a SERVER RESTART in between (orchestrated by the caller):

  save:    prefill the two-hop doc + question Q0, then POST /slots/0?action=save.
           Records n_saved tokens, n_written bytes, save_ms.
  restore: POST /slots/0?action=restore, then ask a DIFFERENT question Q1 that reuses the
           restored prefix. Records n_restored, n_read bytes, restore_ms, tokens reused, correctness.

  rpc-persist-test.py save    <out.jsonl> <filename> <target_tokens> [--url U]
  rpc-persist-test.py restore <out.jsonl> <filename> <target_tokens> [--url U]
  (restore MUST use the same target_tokens as save so the rebuilt doc is byte-identical and the
   restored prefix actually matches — otherwise the follow-up re-prefills instead of reusing.)

The server must be started with --slot-save-path <dir>; <filename> is relative to that dir and
must match across the restart. Expected answer (facts fixed): rack K7, Leeds data hall, row 3.
"""
import glob, json, os, sys, time, urllib.request

A = "NOTE: The Orion build server is installed in rack K7.\n"
B = "NOTE: Rack K7 is located in the Leeds data hall, row 3.\n"
Q0 = "Where is the Orion build server located? Give the rack, the data hall, and the row."
Q1 = "In one sentence, state the rack, the data hall, and the row where the Orion build server is."
MUST = ["k7", "leeds", "row 3"]
SRC = "llama.cpp/src/*.cpp"


def post(url, path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))


def build_doc(url, target):
    src = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob(SRC)))
    lo, hi = 0, len(src)
    while hi - lo > 2000:
        mid = (lo + hi) // 2
        n = len(post(url, "/tokenize", {"content": src[:mid]})["tokens"])
        lo, hi = (mid, hi) if n < target - 400 else (lo, mid)
    body = src[:lo]; cut = len(body) // 50
    return body[:cut] + "\n" + A + body[cut:-cut] + "\n" + B + body[-cut:]


def ask(url, doc, q, n_predict=96):
    prompt = post(url, "/apply-template", {"messages": [{"role": "user", "content": f"<document>\n{doc}\n</document>\n{q}"}]})["prompt"] + "\n</think>\n"
    r = post(url, "/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "cache_prompt": True})
    return r


def main():
    phase, out, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    url = rest[rest.index("--url") + 1] if "--url" in rest else "http://127.0.0.1:8099"
    fn = rest[0]
    rec = {"phase": phase, "ts": time.strftime("%H:%M:%S")}

    if phase == "save":
        target = int(rest[1])
        doc = build_doc(url, target)
        # cache the doc + Q0 so there is a slot to persist
        r = ask(url, doc, Q0)
        rec["prefill_tokens"] = r["timings"]["prompt_n"]
        rec["prefill_ttft_s"] = round(r["timings"]["prompt_ms"] / 1000, 1)
        s = post(url, f"/slots/0?action=save", {"filename": fn})
        rec.update(n_saved=s.get("n_saved"), n_written_bytes=s.get("n_written"),
                   save_ms=round(s.get("timings", {}).get("save_ms", 0), 1),
                   mb_on_disk=round((s.get("n_written") or 0) / 2**20, 1))
    else:  # restore (after restart): slot cache is empty; load it back, then reuse with a DIFFERENT question
        s = post(url, f"/slots/0?action=restore", {"filename": fn})
        rec.update(n_restored=s.get("n_restored"), n_read_bytes=s.get("n_read"),
                   restore_ms=round(s.get("timings", {}).get("restore_ms", 0), 1))
        # rebuild the IDENTICAL doc (same target as save) so the restored prefix matches and is reused
        doc = build_doc(url, int(rest[1]))
        r = ask(url, doc, Q1)
        t = r["timings"]; ans = r["content"].strip()
        norm = ans.lower().replace("*", "").replace(":", " ")  # strip markdown/punct so "row 3" matches "**row**: **3**"
        rec.update(tokens_evaluated=t["prompt_n"], tokens_cached=r.get("tokens_cached"),
                   reuse_ttft_s=round(t["prompt_ms"] / 1000, 1), decode_tps=round(t["predicted_per_second"], 2),
                   correct=all(m in norm for m in MUST), answer=ans)
    open(out, "a").write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
