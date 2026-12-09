# 35B on PC+Xbox+Bastion with a PC memory guard. args: ctx
import sys,os,json,time,subprocess,threading,urllib.parse; sys.path.insert(0,os.path.dirname(__file__))
os.environ.update(RB2="1",BUILD="native",EXTRA="-ts 11,21",MSYS_NO_PATHCONV="1")
import bench
CTX=int(sys.argv[1]); TAG=f"q35-{CTX}"; R=os.path.join(bench.SP,"results")
BIN=r"C:\Users\matt\Projects\tools\llama-vulkan-build\bin"; PCLOG=os.path.join(R,f"{TAG}-pc-rpc.log")
def ps(cmd): return subprocess.run(["powershell","-NoProfile","-Command",cmd],capture_output=True,text=True,timeout=60).stdout.strip()
ps("Stop-Process -Name ggml-rpc-server -Force -ErrorAction SilentlyContinue")
rpc=subprocess.Popen([BIN+r"\ggml-rpc-server.exe","-H","127.0.0.1","-p","50052","-d","Vulkan0,CPU","-t","6"],stdout=open(PCLOG,"w"),stderr=subprocess.STDOUT)
tun=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-o","ExitOnForwardFailure=yes","-o","ServerAliveInterval=15","-R","50070:127.0.0.1:50052",f"matt@{bench.BAST}"])
time.sleep(5)
samples=[]; stop=[False]; tripped=[None]
def guard():
    while not stop[0]:
        try:
            o=ps("$o=Get-CimInstance Win32_OperatingSystem; $p=Get-Process ggml-rpc-server -ErrorAction SilentlyContinue; '{0} {1} {2}' -f [math]::Round($o.FreePhysicalMemory/1KB), [math]::Round($p.WorkingSet64/1MB), [math]::Round($p.PrivateMemorySize64/1MB)")
            free,ws,priv=map(int,o.split()); xb=bench.worker_mem_mb(); r,sw=bench.bast_rss_swap()
            samples.append({"t":round(time.time(),1),"pc_free_mib":free,"pc_rpc_ws_mib":ws,"pc_rpc_private_mib":priv,"xbox_ws_mib":round(xb),"bast_rss_mib":round(r),"bast_swap_mib":sw})
            if free<1024 and not tripped[0]:
                tripped[0]=samples[-1]; print("GUARD TRIPPED",samples[-1],flush=True)
                rpc.kill(); bench.sh("pkill -9 -x llama-server")
        except Exception: pass
        time.sleep(2)
g=threading.Thread(target=guard,daemon=True); g.start()
res={"tag":TAG,"ctx":CTX}
try:
    bench.worker_set_mode("d3d12")
    t0=time.time(); bench.bast_start("/home/matt/xboxai-rpc/models/qwen36-35b-a3b-iq3xxs.gguf",32,CTX,"192.168.0.141:50052,127.0.0.1:50070")
    ok,ls=bench.bast_wait(1500); res["load_ok"]=ok; res["load_s"]=round(ls,1) if ok else ls
    print("server",ok,ls,flush=True)
    if ok and not tripped[0]:
        bench.upload_body(n_predict=64)
        runs=[bench.run_once(cap=600) for _ in range(3)]
        res["short_runs"]=[{k:r.get(k) for k in ("decode_tps","ttft_ms","predicted_n","error")} for r in runs]
        print("short",res["short_runs"],flush=True)
        TOOLS=[{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"]}}}]
        body=json.dumps({"messages":[{"role":"user","content":"What's the weather in Leeds in celsius?"}],"tools":TOOLS,"n_predict":1200,"temperature":0})
        subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}","cat > ~/tool35.json"],input=body.encode(),timeout=30)
        rc,js,_=bench.sh("curl -s -m 600 http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' --data-binary @$HOME/tool35.json",timeout=660)
        try:
            m=json.loads(js)["choices"][0]["message"]; tc=(m.get("tool_calls") or [{}])[0].get("function",{}); a=json.loads(tc.get("arguments") or "{}")
            res["tool"]={"call":tc,"ok":tc.get("name")=="get_weather" and "leeds" in str(a.get("city","")).lower() and a.get("unit") in (None,"c")}
        except Exception as e: res["tool"]={"ok":False,"raw":js[:300],"err":repr(e)}
        print("tool",res["tool"],flush=True)
finally:
    stop[0]=True; g.join(timeout=10)
    res["guard_tripped"]=tripped[0]; res["samples"]=samples
    pk=lambda k: max([s[k] for s in samples],default=None)
    res["peaks"]={"pc_rpc_ws_mib":pk("pc_rpc_ws_mib"),"pc_rpc_private_mib":pk("pc_rpc_private_mib"),"pc_free_min_mib":min([s["pc_free_mib"] for s in samples],default=None),"xbox_ws_mib":pk("xbox_ws_mib"),"bast_rss_mib":pk("bast_rss_mib"),"bast_swap_mib":pk("bast_swap_mib")}
    res["srv_alloc"]=bench.sh("grep -iE 'buffer size|alloc_buffer|failed|KV buffer' ~/bench-srv.log | head -20",timeout=30)[1].splitlines()
    print("peaks",res["peaks"],flush=True)
    bench.sh("pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null")
    rpc.kill(); tun.kill()
    json.dump(res,open(os.path.join(R,f"{TAG}.json"),"w"),indent=2)
