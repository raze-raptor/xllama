# benchmode.py <model-dir> <tag> [n_predict=128] [ctx=4096] [gpu_layers=99]: one headless bench-mode run of stock xllama
# with d3d12 dispatch timing; collects bench-result.csv and the d3d12-phase / profile lines of xllama.log.
import sys,os,time,tempfile,base64,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import perfx
from perfx import wdp
model,tag=sys.argv[1],sys.argv[2]; npred=sys.argv[3] if len(sys.argv)>3 else "128"; ctx=sys.argv[4] if len(sys.argv)>4 else "4096"; gl=sys.argv[5] if len(sys.argv)>5 else "99"
T=tempfile.mkdtemp(); OUT=perfx.OUT
files={"model.txt":model,"bench_hardware.txt":"xbox-series-s","bench_threads.txt":"6","bench_ctx.txt":ctx,"bench_npredict.txt":npred,"bench_maxlen.txt":"0",
       "bench_ubatch.txt":"0","bench_kvq8.txt":"0","bench_flash_attn.txt":"-1","bench_gpu_layers.txt":gl,"bench_ignore_eog.txt":"1","bench_prompt_lookup.txt":"0",
       "bench_run_index.txt":"1","prompt.txt":perfx.PROMPT,"d3d12-dispatch-timing.txt":os.environ.get("DT","1")}
CLEAN=list(files)+["bench.flag","bench-result.csv","bench-result.csv.done","inference-stall.txt"]
def rm(name):
    try: wdp.request("DELETE",f"api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname={perfx.PFN}&filename={name}&path=%5CLocalState")
    except Exception: pass
try:
    for n in ("bench-result.csv","bench-result.csv.done","inference-stall.txt"): rm(n)
    perfx.setknobs()
    for k,v in files.items(): p=os.path.join(T,k); open(p,"w",newline="").write(v); wdp.put(p,"")
    p=os.path.join(T,"bench.flag"); open(p,"w").write("bench"); wdp.put(p,"")
    try: wdp.request("DELETE",f"api/taskmanager/app?package={perfx.b64(perfx.PFN)}")
    except Exception: pass
    time.sleep(4); wdp.request("POST",f"api/taskmanager/app?appid={perfx.b64(perfx.AUMID)}&package={perfx.b64(perfx.PFN)}")
    t=time.time(); done=False
    while time.time()-t<900:
        names=[x[0] for x in wdp.ls("")]
        if "bench-result.csv.done" in names or "inference-stall.txt" in names: done=True; break
        time.sleep(5)
    g=lambda n: (lambda d: d[1] if isinstance(d,tuple) else d)(wdp.get(n))
    csv=g("bench-result.csv") if done else b""; log=g("xllama.log")
    csv=csv.decode() if isinstance(csv,(bytes,bytearray)) else str(csv); log=log.decode("utf-8","replace") if isinstance(log,(bytes,bytearray)) else str(log)
    L=log.splitlines(); start=max([i for i,l in enumerate(L) if "bench" in l.lower() and "start" in l.lower()] or [0])
    keep=[l for l in L[start:] if "d3d12" in l]
    open(os.path.join(OUT,f"bm-{model}-{tag}.csv"),"w").write(csv); open(os.path.join(OUT,f"bm-{model}-{tag}.log"),"w",encoding="utf-8").write("\n".join(keep))
    print(csv); print("\n".join(l for l in keep if "d3d12-phase" in l or "decode" in l.lower())[-4000:])
finally:
    for n in CLEAN: rm(n)
    try: wdp.request("DELETE",f"api/taskmanager/app?package={perfx.b64(perfx.PFN)}")
    except Exception: pass
    time.sleep(3); wdp.request("POST",f"api/taskmanager/app?appid={perfx.b64(perfx.AUMID)}&package={perfx.b64(perfx.PFN)}")
