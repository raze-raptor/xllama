# Hold the 3-node 35B loaded until STOP35 exists. args: tag ctx "<extra llama-server args>" [pc_devices]
import sys,os,json,time,subprocess,threading; sys.path.insert(0,os.path.dirname(__file__))
TAG,CTX,NGL,EXTRA=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; DEVS=sys.argv[5] if len(sys.argv)>5 else "Vulkan0,CPU"
os.environ.update(RB2="1",BUILD="native",EXTRA=EXTRA,MSYS_NO_PATHCONV="1")
import bench
R=os.path.join(bench.SP,"results"); STOP=os.path.join(bench.SP,"STOP35"); READY=os.path.join(bench.SP,"READY35")
for f in (STOP,READY):
    if os.path.exists(f): os.remove(f)
BIN=r"C:\Users\matt\Projects\tools\llama-vulkan-build\bin"
def ps(c): return subprocess.run(["powershell","-NoProfile","-Command",c],capture_output=True,text=True,timeout=60).stdout.strip()
ps("Stop-Process -Name ggml-rpc-server -Force -ErrorAction SilentlyContinue")
CACHE=os.environ.get("RPCCACHE"); env=dict(os.environ,LLAMA_CACHE=CACHE) if CACHE else None
rpc=subprocess.Popen([BIN+r"\ggml-rpc-server.exe","-H","127.0.0.1","-p","50052","-d",DEVS,"-t","6"]+(["-c"] if CACHE else []),env=env,stdout=open(os.path.join(R,f"{TAG}-pc-rpc.log"),"w"),stderr=subprocess.STDOUT)
tun=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-o","ExitOnForwardFailure=yes","-o","ServerAliveInterval=15","-R","50070:127.0.0.1:50052","-L","18099:127.0.0.1:8099",f"matt@{bench.BAST}"])
time.sleep(5); samples=open(os.path.join(R,f"{TAG}-guard.jsonl"),"w"); stop=[False]; tripped=[None]
def guard():
    while not stop[0]:
        try:
            o=ps("$a=(Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue; $p=Get-Process ggml-rpc-server -EA SilentlyContinue; $v=(Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -EA SilentlyContinue).CounterSamples | Measure-Object CookedValue -Maximum; '{0} {1} {2}' -f [int]$a,[int]($p.WorkingSet64/1MB),[int]($v.Maximum/1MB)")
            av,ws,vram=map(int,o.split()); s={"t":round(time.time(),1),"pc_avail_mib":av,"pc_rpc_ws_mib":ws,"vega_dedicated_mib":vram,"xbox_ws_mib":round(bench.worker_mem_mb())}
            samples.write(json.dumps(s)+"\n"); samples.flush()
            if av<1024 and not tripped[0]:
                tripped[0]=s; print("GUARD TRIPPED",s,flush=True); rpc.kill(); bench.sh("pkill -9 -x llama-server")
        except Exception: pass
        time.sleep(3)
threading.Thread(target=guard,daemon=True).start()
try:
    bench.worker_set_mode("d3d12"); bench.sh("pkill -f [l]oadmon.sh; tmux new-session -d -s lmon '~/loadmon.sh > ~/loadmon.log'"); t0=time.time()
    bench.bast_start("/home/matt/xboxai-rpc/models/qwen36-35b-a3b-iq3xxs.gguf",NGL,CTX,"192.168.0.141:50052,127.0.0.1:50070")
    ok,ls=bench.bast_wait(1500); print("server",ok,ls,flush=True)
    bench.sh("pkill -f [l]oadmon.sh; tmux kill-session -t lmon"); subprocess.run(["scp","-i",bench.KEY,f"matt@{bench.BAST}:loadmon.log",os.path.join(R,f"{TAG}-loadmon.log")])
    if ok: open(READY,"w").write(json.dumps({"load_s":ls,"t0":t0}))
    while ok and not os.path.exists(STOP) and not tripped[0] and rpc.poll() is None: time.sleep(2)
finally:
    stop[0]=True; bench.sh("cp ~/bench-srv.log ~/bench-srv-last.log; pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null")
    subprocess.run(["scp","-i",bench.KEY,f"matt@{bench.BAST}:bench-srv-last.log",os.path.join(R,f"{TAG}-srv.log")])
    open(os.path.join(R,f"{TAG}-worker.log"),"w").write(bench.worker_log() or "")
    rpc.kill(); tun.kill(); print("stopped",tripped[0],flush=True)
