import sys,time,subprocess
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"
KEY=bench.KEY
def fulllog():
    r=subprocess.run(["ssh","-i",KEY,f"matt@{bench.BAST}","cat ~/bench-srv.log"],capture_output=True,text=True,timeout=30)
    return r.stdout
def try_load(ngl,ctx,mode):
    print(f"\n########## {mode} ngl={ngl} ctx={ctx} ##########",flush=True)
    if not bench.worker_set_mode(mode): print("worker not listening"); return
    bench.bast_start(Q4,ngl,ctx,f"{bench.XBOX}:50052")
    ok,info=bench.bast_wait(260)
    log=fulllog()
    # key lines: buffer sizes, alloc failures, device placement
    for l in log.splitlines():
        k=l.lower()
        if any(s in k for s in ["buffer size","kv cache","failed","alloc","unable","rpc ","offload","model buffer","compute buffer","cpu_mapped","mib","gib","create_context","tensors:"]):
            print("  |",l,flush=True)
    print("  RESULT:",ok,("OK" if ok else str(info)[:60]),flush=True)
    # worker side
    try:
        wl=bench.worker_log().splitlines()
        for l in wl[-15:]:
            if any(s in l.lower() for s in ["budget","refus","alloc","buffer","d3d12","weights","error"]): print("  W|",l,flush=True)
    except Exception as e: print("  worker log err",e,flush=True)
try_load(20,4096,"cpu")   # weights fit, KV failed — see which buffer
try_load(20,2048,"cpu")   # half KV — does it fit?
