#!/usr/bin/env python3
"""Send N chat requests to a local llama-server; record TTFT (stream), server timings, answers.
  rpc-repeat-requests.py <out.jsonl> [--n 6] [--url http://127.0.0.1:8099]"""
import argparse, json, time, urllib.request
Q = ["A server has 3 disks of 4 TB in RAID 5. How much usable storage, and how many disks can fail? One sentence.",
     "What is 17 * 23? Answer with the number only.",
     "Name the Linux command that shows listening TCP ports with their processes. One line.",
     "A train leaves at 14:35 and arrives at 17:10. How long is the journey? Answer in hours and minutes.",
     "Write a Python one-liner that reverses the string s.",
     "Which is larger, 2^10 or 10^3, and by how much?"]
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--url", default="http://127.0.0.1:8099")
a = ap.parse_args()
for i in range(a.n):
    body = {"messages": [{"role": "user", "content": Q[i % len(Q)]}], "temperature": 0, "max_tokens": 96, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}, "timings_per_token": False}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; txt = []; timings = None; err = None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                d = json.loads(line[6:])
                if d.get("timings"): timings = d["timings"]
                for c in d.get("choices", []):
                    t = (c.get("delta") or {}).get("content")
                    if t:
                        if ttft is None: ttft = time.time() - t0
                        txt.append(t)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    rec = {"i": i, "q": Q[i % len(Q)], "ok": err is None and bool(txt), "ttft_s": ttft and round(ttft, 2), "total_s": round(time.time() - t0, 2),
           "prompt_n": timings and timings.get("prompt_n"), "prompt_tps": timings and round(timings.get("prompt_per_second", 0), 2),
           "predicted_n": timings and timings.get("predicted_n"), "decode_tps": timings and round(timings.get("predicted_per_second", 0), 2),
           "error": err, "answer": "".join(txt)}
    open(a.out, "a").write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "q"}), flush=True)
