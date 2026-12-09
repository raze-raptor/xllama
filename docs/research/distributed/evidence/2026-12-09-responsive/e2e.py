# End-to-end: router + cluster.sh auto + PC disconnect + PC-local fast model.
import sys,os,json,time,subprocess,threading,urllib.request; sys.path.insert(0,os.path.dirname(__file__)); import bench
R=os.path.join(bench.SP,"results"); BIN=r"C:\Users\matt\Projects\tools\llama-vulkan-build\bin"; LOG=[]
def log(*a): s=time.strftime("%T")+" "+" ".join(map(str,a)); print(s,flush=True); LOG.append(s)
def ps(c): return subprocess.run(["powershell","-NoProfile","-Command",c],capture_output=True,text=True,timeout=60).stdout.strip()
def health():
    try: return json.loads(urllib.request.urlopen("http://127.0.0.1:18090/health",timeout=10).read())
    except urllib.error.HTTPError as e: return json.loads(e.read())
    except Exception as e: return {"err":repr(e)[:80]}
def ask(q,model="auto",tools=None,n=64):
    b={"model":model,"messages":[{"role":"user","content":q}],"max_tokens":n,"temperature":0,"stream":True}
    if tools: b["tools"]=tools
    t=time.time(); first=None
    try:
        r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18090/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=1800)
        body=b""
        for line in r:
            if first is None and b'"content"' in line or b'tool_calls' in line: first=first or time.time()
            body+=line
        return {"status":r.status,"routed":r.headers.get("X-Routed-To"),"ttft_s":round((first or time.time())-t,2),"total_s":round(time.time()-t,2),"ok_body":b"[DONE]" in body}
    except urllib.error.HTTPError as e: return {"status":e.code,"total_s":round(time.time()-t,2),"body":e.read()[:200].decode()}
    except Exception as e: return {"status":None,"total_s":round(time.time()-t,2),"err":repr(e)[:120]}
def wait_for(name,limit):
    t=time.time()
    while time.time()-t<limit:
        h=health()
        if name in h.get("backends",[]): return round(time.time()-t,1)
        time.sleep(3)
    return None
TOOLS=[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
env=dict(os.environ,LLAMA_CACHE=r"C:\Users\matt\Projects\tools\rpc-cache")
ps("Stop-Process -Name ggml-rpc-server,llama-server -Force -EA SilentlyContinue")
rpc=subprocess.Popen([BIN+r"\ggml-rpc-server.exe","-H","127.0.0.1","-p","50052","-d","Vulkan0,CPU","-t","6","-c"],env=env,stdout=open(os.path.join(R,"e2e-pc-rpc.log"),"w"),stderr=subprocess.STDOUT)
tun=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-o","ExitOnForwardFailure=yes","-o","ServerAliveInterval=15","-R","50070:127.0.0.1:50052","-R","50071:127.0.0.1:8098","-L","18090:127.0.0.1:8090",f"matt@{bench.BAST}"])
stop=[False]
def guard():
    while not stop[0]:
        try:
            if int(float(ps("(Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue")))<1024: log("GUARD TRIPPED"); rpc.kill(); ps("Stop-Process -Name llama-server -Force -EA SilentlyContinue")
        except Exception: pass
        time.sleep(3)
threading.Thread(target=guard,daemon=True).start()
res={}
try:
    bench.worker_set_mode("d3d12"); time.sleep(3)
    bench.sh("tmux kill-session -t router 2>/dev/null; tmux kill-session -t cluster 2>/dev/null; pkill -x llama-server; tmux new-session -d -s router 'python3 ~/router.py 2> ~/router.log'; tmux new-session -d -s cluster '~/cluster.sh auto > ~/cluster-auto.log 2>&1'")
    t0=time.time(); res["big_ready_s"]=wait_for("big",1500); log("big ready",res["big_ready_s"])
    res["quick_on_big"]=ask("What is 2+2? Answer with the number."); log("quick",res["quick_on_big"])
    res["hard_on_big"]=ask("What's the weather in Leeds?",tools=TOOLS); log("hard",res["hard_on_big"])
    res["override_q14_while_big"]=ask("hi",model="q14"); log("override q14",res["override_q14_while_big"])
    out={}
    th=threading.Thread(target=lambda: out.update(ask("Write a 300-word story about a lighthouse.",model="hard",n=400))); th.start(); time.sleep(8)
    kt=time.time(); rpc.kill(); log("PC node killed mid-request"); th.join(); res["inflight_after_kill"]=dict(out,seconds_after_kill=round(time.time()-kt,1)); log("inflight",res["inflight_after_kill"])
    res["during_relaunch"]=ask("What is 3+3?"); log("during relaunch",res["during_relaunch"])
    res["q14_ready_after_kill_s"]=wait_for("q14",900); log("q14 ready after",res["q14_ready_after_kill_s"])
    res["quick_on_q14"]=ask("What is 2+2? Answer with the number."); log("quick q14",res["quick_on_q14"])
    pcl=subprocess.Popen([BIN+r"\llama-server.exe","-m",r"C:\Users\matt\.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf","-ngl","99","-c","16384","--host","127.0.0.1","--port","8098","--jinja"],stdout=open(os.path.join(R,"e2e-pc9b.log"),"w"),stderr=subprocess.STDOUT)
    res["pc_ready_s"]=wait_for("pc",300); log("pc ready",res["pc_ready_s"])
    res["quick_on_pc"]=ask("What is 2+2? Answer with the number."); log("quick pc",res["quick_on_pc"])
    res["hard_on_pc"]=ask("What's the weather in Leeds?",tools=TOOLS); log("hard (big down)",res["hard_on_pc"])
    res["override_pc"]=ask("hi",model="pc"); log("override pc",res["override_pc"])
    res["health_final"]=health()
finally:
    stop[0]=True; res["log"]=LOG
    res["router_log"]=bench.sh("cat ~/router.log; tail -5 ~/cluster-auto.log")[1]
    json.dump(res,open(os.path.join(R,"e2e.json"),"w"),indent=1)
