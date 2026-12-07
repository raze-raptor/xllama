#!/usr/bin/env python3
"""Two-hop long-context probe against a local llama-server.
Fact A near the start, fact B near the end, real source code between; the question needs both.
Run 1 = cold; run 2 = same prefix, different question (prefix-cache reuse).
  rpc-longctx-probe.py <target_tokens> <out.jsonl> [--url ...]"""
import glob, json, sys, time, urllib.request
target, out = int(sys.argv[1]), sys.argv[2]
url = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else "http://127.0.0.1:8099"
def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
A = "NOTE: The Orion build server is installed in rack K7.\n"
B = "NOTE: Rack K7 is located in the Leeds data hall, row 3.\n"
src = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob("llama.cpp/src/*.cpp")))
lo, hi = 0, len(src)          # binary-search filler length to hit the token target
while hi - lo > 2000:
    mid = (lo + hi) // 2
    n = len(post("/tokenize", {"content": src[:mid]})["tokens"])
    lo, hi = (mid, hi) if n < target - 400 else (lo, mid)
body = src[:lo]; cut = len(body) // 50
doc = body[:cut] + "\n" + A + body[cut:-cut] + "\n" + B + body[-cut:]
Q = [("Using only the document: in which data hall and row is the Orion build server? Answer in one short sentence.", ["leeds", "3"]),
     ("Using only the document: which rack holds the Orion build server, and where is that rack? One sentence.", ["k7", "leeds"])]
for i, (q, must) in enumerate(Q):
    # model's own template (Spark: <|User|>/<|Bot|><think>); empty think block = answer directly
    prompt = post("/apply-template", {"messages": [{"role": "user", "content": f"<document>\n{doc}\n</document>\n{q}"}]})["prompt"] + "\n</think>\n"
    t0 = time.time()
    r = post("/completion", {"prompt": prompt, "n_predict": 48, "temperature": 0, "cache_prompt": True})
    t = r["timings"]; ans = r["content"].strip()
    rec = {"run": ["cold", "reused_prefix"][i], "prompt_tokens": t["prompt_n"] + r.get("tokens_cached", 0) if i else t["prompt_n"],
           "prompt_evaluated": t["prompt_n"], "tokens_cached": r.get("tokens_cached"), "ttft_s": round(t["prompt_ms"] / 1000, 1),
           "prefill_tps": round(t["prompt_per_second"], 1), "decode_tps": round(t["predicted_per_second"], 2),
           "wall_s": round(time.time() - t0, 1), "fact_gap_chars": len(doc) - 2 * cut,
           "correct": all(m in ans.lower() for m in must), "answer": ans}
    open(out, "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
