# Validate worker 0.1.0.8 (RAM-resident RPC buffers + packed D3D12 weights) on the 4B model.
import sys,os,json,time,re,base64,urllib.parse
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench, correctness
bench.repin()
M="/home/matt/xboxai-rpc/models/spark-x26-4b-q4km.gguf"
RES=os.path.join(bench.SP,"results"); EP=f"{bench.XBOX}:50052"
STOCK="GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14"
try: bench.req('DELETE','api/taskmanager/app?package='+urllib.parse.quote(base64.b64encode(STOCK.encode()).decode()),timeout=60)
except Exception as e: print("stock",e)
def answers(tag):
    out={}
    for name,q,chk in correctness.CHECKS:
        a=correctness.ask(q); out[name]={"pass":bool(chk(a)),"ans":a}
        print(f"  [{tag}] {name} pass={out[name]['pass']} :: {a[:90]!r}",flush=True)
    return out
def wlog_tail(n=40):
    bench.worker_stop(); time.sleep(3)
    log=bench.worker_log(); s=log.rfind('[rpcworker] start')
    return [l for l in log[s:].splitlines() if l.strip()][-n:]
R={}
# A) CPU reference answers (same model/placement/ctx)
bench.worker_set_mode("cpu"); bench.bast_start(M,10,4096,EP); ok,_=bench.bast_wait(240); print("cpu server",ok,flush=True)
R["cpu"]=answers("cpu")
# B) fixed D3D12: 3 warm 200-token runs with memory sampling
R["bench"]=bench.bench_config("fix-4b-d3d12-ngl10-c4k",M,10,4096,"d3d12")
R["bench_wlog"]=bench.worker_log().splitlines()[-30:]
print("BENCH",json.dumps({k:R["bench"].get(k) for k in ("decode_tps_med","ttft_ms_med","peak_rss_mib","peak_swap_mib","peak_ws_mib","last_token_line","error")}),flush=True)
# C) correctness on fixed D3D12, then unload/reload the model with the worker kept running
bench.worker_set_mode("d3d12"); bench.bast_start(M,10,4096,EP); ok,_=bench.bast_wait(240); print("d3d12 server",ok,flush=True)
R["d3d12_load1"]=answers("d3d12")
bench.bast_start(M,10,4096,EP); ok,_=bench.bast_wait(240); print("reloaded (worker kept running)",ok,flush=True)
R["d3d12_load2"]=answers("d3d12-reload")
R["wlog_after_reload"]=wlog_tail()
for l in R["wlog_after_reload"]: print("  W|",l[:200],flush=True)
R["match_cpu"]={k:R["cpu"][k]["ans"]==R["d3d12_load1"][k]["ans"] for k in R["cpu"]}
R["match_reload"]={k:R["d3d12_load1"][k]["ans"]==R["d3d12_load2"][k]["ans"] for k in R["cpu"]}
print("MATCH vs CPU:",R["match_cpu"],"| MATCH after reload:",R["match_reload"],flush=True)
json.dump(R,open(os.path.join(RES,"fix4b.json"),"w"),indent=2)
print("=== FIX4B DONE ===",flush=True)
