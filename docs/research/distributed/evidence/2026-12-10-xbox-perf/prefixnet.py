# rpcperf.py <gguf on Bastion> <cpu|d3d12> <tag> [reps=3] [ntok=128]: Xbox rpcworker holds every layer (-ngl 99),
# Bastion llama-server is the RPC client. Same prompt/lengths as perfx.py; timings from llama-server.
import sys,os,json,time,subprocess
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import bench, perfx
from perfx import wdp
gguf,mode,tag=sys.argv[1],sys.argv[2],sys.argv[3]; reps=int(sys.argv[4]) if len(sys.argv)>4 else 3; n=int(sys.argv[5]) if len(sys.argv)>5 else 128
EXTRA=os.environ.get("EXTRA","")
def stop_stock():
    try: wdp.request("DELETE",f"api/taskmanager/app?package={perfx.b64(perfx.PFN)}")
    except Exception: pass
def req(body):
    r=subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}","curl -s -m 900 http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-"],input=json.dumps(body),capture_output=True,text=True,timeout=960)
    return json.loads(r.stdout)
rec={"ngl":os.environ.get("NGL","99"),"xcfg":os.environ.get("XCFG",""),"xgpu_mb":os.environ.get("XGPU_MB","3300"),"gguf":gguf,"mode":mode,"tag":tag,"extra":EXTRA,"runs":[]}
try:
    stop_stock(); time.sleep(3)
    assert bench.worker_set_mode(mode), "worker port not open"
    bench.sh("pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null; rm -f ~/bench-srv.log"); time.sleep(2)
    t0=time.time()
    bench.sh(f"tmux new-session -d -s bench 'cd ~/xboxai-rpc/build/native/bin && GGML_RPC=1 GGML_RPC_GRAPH_CACHE_MAX={os.environ.get('GCM','')} ./llama-server -m ~/xboxai-rpc/models/{gguf} -ngl {os.environ.get('NGL','99')} -c 4096 -t 4 --rpc {bench.XBOX}:50052 --host 127.0.0.1 --port 8099 --no-warmup {EXTRA} > ~/bench-srv.log 2>&1'")
    ok,info=bench.bast_wait(900); rec["load_s"]=round(time.time()-t0,1); print(gguf,mode,"load",rec["load_s"],ok,flush=True)
    assert ok, info
    for i in range(reps+1):
        b={"messages":[{"role":"system","content":perfx.PROMPT},{"role":"user","content":f"Question {i}: summarise point {i+1} in one line."}],"n_predict":n,"temperature":0,"seed":1,"ignore_eos":True,"cache_prompt":os.environ.get("CACHE","0")=="1"}
        nd=lambda: bench.sh("awk '/:/{r+=$2;t+=$10} END{print r,t}' /proc/net/dev")[1].split()
        n0=nd(); d=req(b); n1=nd(); t=d.get("timings",{})
        print("net MB rx",(int(n1[0])-int(n0[0]))/1e6,"tx",(int(n1[1])-int(n0[1]))/1e6,flush=True)
        run={"warmup":i==0,"prompt_n":t.get("prompt_n"),"prefill_tps":round(t.get("prompt_per_second",0),1),"ttft_s":round(t.get("prompt_ms",0)/1000,3),
             "predicted_n":t.get("predicted_n"),"decode_tps":round(t.get("predicted_per_second",0),2),"text_head":d["choices"][0]["message"].get("content","")[:100]}
        rec["runs"].append(run); print(i,{k:run[k] for k in ("prefill_tps","ttft_s","decode_tps","predicted_n","prompt_n")},flush=True)
    rec["peak_ws_mib"]=bench.worker_mem_mb()
    ws=sorted(r["decode_tps"] for r in rec["runs"] if not r["warmup"]); rec["decode_median"]=ws[len(ws)//2]
    rec["worker_log_tail"]=bench.worker_log()[-6000:]
    print("median decode",rec["decode_median"],"worker WS",rec["peak_ws_mib"],flush=True)
finally:
    bench.sh("pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null")
    json.dump(rec,open(os.path.join(perfx.OUT,f"prefix-{gguf}-{mode}-{tag}.json"),"w"),indent=1)
