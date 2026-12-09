import sys,os,json,time,subprocess,urllib.request; sys.path.insert(0,os.path.dirname(__file__)); import bench
def ps(c): return subprocess.run(["powershell","-NoProfile","-Command",c],capture_output=True,text=True,timeout=60).stdout.strip()
av=int(float(ps("(Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue"))); print("PC available MiB",av,flush=True)
if av<5000: print("not enough headroom; skipped"); sys.exit()
BIN=r"C:\Users\matt\Projects\tools\llama-vulkan-build\bin"; res={"pc_avail_before":av}
srv=subprocess.Popen([BIN+r"\llama-server.exe","-m",r"C:\Users\matt\.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf","-ngl","99","-c","4096","--host","127.0.0.1","--port","8098","--jinja"],stdout=open(os.path.join(bench.SP,"results","pcroute-9b.log"),"w"),stderr=subprocess.STDOUT)
tun=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-o","ExitOnForwardFailure=yes","-R","50071:127.0.0.1:8098","-L","18090:127.0.0.1:8090",f"matt@{bench.BAST}"])
def ask(q,model="auto",tools=None):
    b={"model":model,"messages":[{"role":"user","content":q}],"max_tokens":64,"temperature":0,"stream":True}
    if tools: b["tools"]=tools
    t=time.time(); first=None; body=b""
    r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18090/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=300)
    for l in r:
        if first is None and (b'"content":"' in l or b"tool_calls" in l): first=time.time()
        body+=l
    txt="".join(json.loads(x[5:]).get("choices",[{}])[0].get("delta",{}).get("content") or "" for x in body.decode().splitlines() if x.startswith("data: {"))
    return {"routed":r.headers.get("X-Routed-To"),"ttft_s":round(first-t,2) if first else None,"total_s":round(time.time()-t,2),"answer":txt[:60],"tool":b"get_weather" in body}
try:
    bench.sh("tmux kill-session -t router 2>/dev/null; tmux new-session -d -s router 'python3 ~/router.py 2> ~/router.log'")
    t=time.time()
    while time.time()-t<180:
        try:
            if "pc" in json.loads(urllib.request.urlopen("http://127.0.0.1:18090/health",timeout=5).read()).get("backends",[]): break
        except Exception: pass
        time.sleep(2)
    res["pc_up_s"]=round(time.time()-t,1)
    ask("Say hi.")  # warm
    res["quick"]=[ask("What is the capital of Australia? One word."),ask("What is 12 times 12? Number only."),ask("Name a primary colour. One word.")]
    res["hard_tools"]=ask("What's the weather in Leeds?",tools=[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])
    res["override_pc"]=ask("Say hi.",model="pc")
    res["pc_avail_during"]=int(float(ps("(Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue")))
    for k,v in res.items(): print(k,v,flush=True)
finally:
    srv.kill(); tun.kill(); bench.sh("tmux kill-session -t router")
    json.dump(res,open(os.path.join(bench.SP,"results","pcroute.json"),"w"),indent=1)
