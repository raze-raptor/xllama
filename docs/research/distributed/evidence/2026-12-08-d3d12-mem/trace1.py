import sys,base64,urllib.parse,time
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench
bench.repin()
STOCK="GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14"
try: bench.req('DELETE','api/taskmanager/app?package='+urllib.parse.quote(base64.b64encode(STOCK.encode()).decode()),timeout=60)
except Exception as e: print("stock",e)
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"
for ngl,ctx in [(19,4096),(14,4096)]:
    print(f"\n######## d3d12 ngl{ngl} c{ctx} ########",flush=True)
    bench.worker_set_mode("d3d12")
    bench.bast_start(Q4,ngl,ctx,f"{bench.XBOX}:50052")
    ok,info=bench.bast_wait(200); print("server ok:",ok,flush=True)
    rc,out,_=bench.sh("grep -E 'alloc_buffer|RPC0|failed|buffer size' ~/bench-srv.log | tail -8",timeout=20); print("BASTION:\n"+out,flush=True)
    bench.sh("pkill -9 -f llama-server",timeout=20)
    bench.worker_stop(); time.sleep(4)
    log=bench.worker_log()
    print("WORKER LOG ("+str(len(log))+" bytes):",flush=True)
    for l in log.splitlines():
        if any(s in l for s in ["rpcworker","xllama","alloc","refused","budget","D3D12","xbox0","failed","device"]): print("  ",l[:220],flush=True)
