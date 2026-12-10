# Shared start/stop/req for correct.py (same commands as rpcperf.py; llama-server needs --jinja for tool calls).
import os,json,time,subprocess,bench,perfx
from perfx import wdp
def req(body):
    r=subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}","curl -s -m 900 http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-"],input=json.dumps(body),capture_output=True,text=True,timeout=960)
    return json.loads(r.stdout)
def start(gguf,mode):
    try: wdp.request("DELETE",f"api/taskmanager/app?package={perfx.b64(perfx.PFN)}")
    except Exception: pass
    time.sleep(3); assert bench.worker_set_mode(mode)
    bench.sh("pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null"); time.sleep(2)
    bench.sh(f"tmux new-session -d -s bench 'cd ~/xboxai-rpc/build/native/bin && GGML_RPC=1 GGML_RPC_GRAPH_CACHE_MAX={os.environ.get('GCM','')} ./llama-server -m ~/xboxai-rpc/models/{gguf} -ngl {os.environ.get('NGL','99')} -c 4096 -t 4 --jinja --rpc {bench.XBOX}:50052 --host 127.0.0.1 --port 8099 --no-warmup > ~/bench-srv.log 2>&1'")
    ok,info=bench.bast_wait(900); assert ok,info
def stop(): bench.sh("pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null")
