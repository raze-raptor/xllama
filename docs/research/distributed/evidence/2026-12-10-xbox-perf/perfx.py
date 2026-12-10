# perfx.py <model> <gpu_layers|default> <tag> [reps=3] [ntok=128]: native stock-xllama benchmark over the LAN API.
# Sets LocalState gguf_gpu_layers.txt, restarts the app, times cold load (first request), then 1 warmup + reps
# streamed runs with a fixed ~500-token prompt, temp 0, seed 1, ignore_eos. Samples xllama.exe memory + GPU% from Device Portal.
import sys,os,json,time,base64,threading,urllib.request,tempfile
sys.path.insert(0,r"C:\Users\matt\Projects\XboxAI-Bench\scripts"); import wdp
API="http://192.168.0.141:11434"; PFN="GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14"; AUMID="GianlucaMazza.xllama_pj67f1fcj4n14!xllama"
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"results"); os.makedirs(OUT,exist_ok=True)
b64=lambda s: base64.b64encode(s.encode()).decode()
FACTS=" ".join(f"Station {i} records a temperature of {10+i%17} degrees, humidity {40+i%31} percent and wind from the {['north','east','south','west'][i%4]}." for i in range(28))
PROMPT=FACTS+"\nUsing the station records above, write a long, detailed weather report that discusses every station in order."
def chat(model,prompt,n,timeout=900):
    b={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0,"seed":1,"max_tokens":n,"ignore_eos":True,"stream":True,"stream_options":{"include_usage":True}}
    if os.environ.get("NCTX"): b["options"]={"num_ctx":int(os.environ["NCTX"])}
    t0=time.perf_counter(); ttft=None; usage=None; txt=[]; extra={}
    r=urllib.request.urlopen(urllib.request.Request(API+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=timeout)
    for raw in r:
        l=raw.decode("utf-8","replace").strip()
        if not l.startswith("data:") or l[5:].strip()=="[DONE]": continue
        ev=json.loads(l[5:])
        if ev.get("usage"): usage=ev["usage"]
        for k in ("timings","xllama"):
            if k in ev: extra[k]=ev[k]
        for c in ev.get("choices",[]):
            d=c.get("delta",{}); s=(d.get("content") or "")+(d.get("reasoning_content") or "")
            if s:
                if ttft is None: ttft=time.perf_counter()-t0
                txt.append(s)
    return {"ttft":ttft,"total":time.perf_counter()-t0,"usage":usage,"text":"".join(txt),**extra}
def setknob(v):
    p=os.path.join(tempfile.gettempdir(),"gguf_gpu_layers.txt"); open(p,"w").write(str(v)); wdp.put(p,"")
def setknobs():
    # KNOBS="d3d12-prefill-columns.txt=4,d3d12-rope.txt=1": each file is written (value 0 turns a flag off)
    for kv in filter(None,os.environ.get("KNOBS","").split(",")):
        k,v=kv.split("="); p=os.path.join(tempfile.gettempdir(),k); open(p,"w").write(v); wdp.put(p,"")
def restart():
    try: wdp.request("DELETE",f"api/taskmanager/app?package={b64(PFN)}")
    except Exception as e: print("stop",e)
    time.sleep(4); wdp.request("POST",f"api/taskmanager/app?appid={b64(AUMID)}&package={b64(PFN)}")
    t=time.time()
    while time.time()-t<120:
        try:
            if b'"ok"' in urllib.request.urlopen(API+"/health",timeout=3).read(): return
        except Exception: pass
        time.sleep(1)
    raise SystemExit("app did not come up")
mem={"peak_ws":0,"peak_priv":0,"gpu":[]}; stop=[False]
def sampler():
    while not stop[0]:
        try:
            ps=json.loads(wdp.request("GET","api/resourcemanager/processes",timeout=10)[1])["Processes"]
            for p in ps:
                if p.get("ImageName","").lower()=="xllama.exe":
                    mem["peak_ws"]=max(mem["peak_ws"],p.get("WorkingSetSize",0)); mem["peak_priv"]=max(mem["peak_priv"],p.get("PrivateWorkingSet",0) or p.get("TotalCommit",0))
            sp=json.loads(wdp.request("GET","api/resourcemanager/systemperf",timeout=10)[1])
            g=sp.get("GPUData",{}).get("AvailableAdapters",[{}])[0].get("EnginesUtilization")
            if g: mem["gpu"].append(max(g))
        except Exception: pass
        time.sleep(1)
if __name__=="__main__":
    model,gl,tag=sys.argv[1],sys.argv[2],sys.argv[3]; reps=int(sys.argv[4]) if len(sys.argv)>4 else 3; n=int(sys.argv[5]) if len(sys.argv)>5 else 128
    setknob(-1 if gl=="default" else int(gl)); setknobs(); restart()
    th=threading.Thread(target=sampler,daemon=True); th.start()
    t0=time.perf_counter(); c=chat(model,"hi",4); cold=time.perf_counter()-t0
    rec={"knobs":os.environ.get("KNOBS",""),"model":model,"gpu_layers":gl,"tag":tag,"cold_first_request_s":round(cold,2),"runs":[]}
    print(model,gl,"cold",round(cold,2),flush=True)
    for i in range(reps+1):
        r=chat(model,f"Report number {i} ({time.time_ns()%997}).\n"+PROMPT,n); u=r["usage"] or {}
        nc=u.get("completion_tokens") or 0; npt=u.get("prompt_tokens")
        run={"warmup":i==0,"ttft_s":round(r["ttft"],3),"total_s":round(r["total"],3),"prompt_tokens":npt,"completion_tokens":nc,
             "decode_tps":round((nc-1)/(r["total"]-r["ttft"]),2) if nc>1 else None,"prefill_tps_est":round(npt/r["ttft"],1) if npt else None,
             "timings":r.get("timings"),"text_head":r["text"][:120]}
        rec["runs"].append(run); print(i,{k:run[k] for k in ("ttft_s","decode_tps","prefill_tps_est","completion_tokens","prompt_tokens")},flush=True)
    stop[0]=True; time.sleep(1.5)
    rec["peak_ws_mib"]=round(mem["peak_ws"]/2**20); rec["peak_priv_mib"]=round(mem["peak_priv"]/2**20); rec["gpu_util_samples"]=mem["gpu"][-60:]
    ws=[r["decode_tps"] for r in rec["runs"] if not r["warmup"]] or [0]; rec["decode_median"]=sorted(ws)[len(ws)//2]
    print("median decode",rec["decode_median"],"peak WS MiB",rec["peak_ws_mib"],flush=True)
    json.dump(rec,open(os.path.join(OUT,f"{model}-{tag}.json"),"w"),indent=1)
