# authcheck.py: llama-server --api-key and slot admission through the Xbox worker (throwaway key, never printed)
import bench, perfx, json, os, secrets, subprocess, time, threading
gguf = "spark-x26-4b-q4km.gguf"; key = secrets.token_hex(16); res = {}
def req(path, body=None, auth=None, timeout=600):
    hdr = f"-H 'Authorization: Bearer {auth}'" if auth else ""
    data = "--data-binary @-" if body else ""
    cmd = f"curl -s -m {timeout} -o /tmp/ac.$$ -w '%{{http_code}}' {hdr} -H 'Content-Type: application/json' {data} http://127.0.0.1:8099{path}; echo; cat /tmp/ac.$$; rm -f /tmp/ac.$$"
    r = subprocess.run(["ssh", "-i", bench.KEY, f"matt@{bench.BAST}", cmd], input=json.dumps(body) if body else "", capture_output=True, text=True, timeout=timeout + 60)
    code, _, rest = r.stdout.partition(chr(10))
    try: d = json.loads(rest or "{}")
    except Exception: d = {}
    return int(code or 0), d
assert bench.worker_set_mode("d3d12"), "worker port not open"
try:
    bench.sh(f"tmux new-session -d -s bench 'cd ~/xboxai-rpc/build/native/bin && GGML_RPC_GRAPH_CACHE_MAX=32 ./llama-server -m ~/xboxai-rpc/models/{gguf} -ngl 99 -c 4096 -np 2 -t 4 -ctxcp 0 --rpc {bench.XBOX}:50052 --host 127.0.0.1 --port 8099 --no-warmup --api-key {key} > ~/bench-srv.log 2>&1'")
    ok, info = bench.bast_wait(900); assert ok, info
    b = {"messages": [{"role": "user", "content": "Count from 1 to 40."}], "n_predict": 96, "temperature": 0, "ignore_eos": True}
    res["no_key"] = req("/v1/chat/completions", b)[0]
    res["wrong_key"] = req("/v1/chat/completions", b, "x" * 32)[0]
    res["health_no_key"] = req("/health")[0]
    res["good_key"] = req("/v1/chat/completions", b, key)[0]
    out = []
    def one(i):
        t = time.time(); s, d = req("/v1/chat/completions", b, key); out.append((i, s, round(time.time() - t, 2), d.get("timings", {}).get("predicted_per_second")))
    th = [threading.Thread(target=one, args=(i,)) for i in range(4)]; t0 = time.time()
    [t.start() for t in th]; [t.join() for t in th]
    res["concurrent_4_on_2_slots"] = sorted(out); res["concurrent_wall_s"] = round(time.time() - t0, 2)
finally:
    bench.sh("pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null")
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(perfx.OUT, "auth-admission.json"), "w"), indent=1)
