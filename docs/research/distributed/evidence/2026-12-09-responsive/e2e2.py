# PC-free checks: router lost-worker fix (Xbox stopped under q14), reasoning budget + streaming on Bonsai (Bastion only).
import sys,os,json,time,subprocess,threading,urllib.request; sys.path.insert(0,os.path.dirname(__file__)); import bench
R=os.path.join(bench.SP,"results"); res={}
def log(*a): print(time.strftime("%T"),*a,flush=True)
def post(port,body,stream=False):
    t=time.time(); first=None; body=dict(body,stream=stream); out=b""
    try:
        r=urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=1800)
        if stream:
            for line in r:
                if first is None and (b'"content":"' in line or b'"reasoning_content":"' in line): first=time.time()
                out+=line
        else: out=r.read(); first=time.time()
        return {"status":r.status,"routed":r.headers.get("X-Routed-To"),"first_s":round(first-t,2) if first else None,"total_s":round(time.time()-t,2),"body":out.decode(errors="replace")}
    except urllib.error.HTTPError as e: return {"status":e.code,"total_s":round(time.time()-t,2),"body":e.read()[:200].decode()}
    except Exception as e: return {"status":None,"total_s":round(time.time()-t,2),"err":repr(e)[:100]}
def health():
    try: return json.loads(urllib.request.urlopen("http://127.0.0.1:18090/health",timeout=10).read())
    except urllib.error.HTTPError as e: return json.loads(e.read())
    except Exception as e: return {"err":repr(e)}
tun=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-L","18090:127.0.0.1:8090","-L","18099:127.0.0.1:8099",f"matt@{bench.BAST}"]); time.sleep(3)
try:
    # B: router fix, live
    bench.worker_set_mode("d3d12"); time.sleep(3)
    bench.sh("tmux kill-session -t router; tmux kill-session -t cluster; pkill -x llama-server; rm -f ~/cluster-srv.log; tmux new-session -d -s router 'python3 ~/router.py 2> ~/router.log'; tmux new-session -d -s cluster '~/cluster.sh auto > ~/cluster-auto.log 2>&1'")
    t=time.time()
    while "q14" not in health().get("backends",[]) and time.time()-t<900: time.sleep(3)
    res["q14_load_s"]=round(time.time()-t); log("q14 up",res["q14_load_s"])
    q={"model":"auto","messages":[{"role":"user","content":"What is 2+2? Answer with the number."}],"max_tokens":16}
    r=post(18090,q,True); res["before"]={k:r.get(k) for k in ("status","routed","total_s")}; log("before",res["before"])
    bench.worker_stop(); kt=time.time(); log("Xbox worker stopped")
    r=post(18090,q,True); res["right_after_stop"]={k:r.get(k) for k in ("status","routed","total_s")}|{"body":r["body"][:160],"s_after_stop":round(time.time()-kt,1)}; log("after stop",res["right_after_stop"])
    time.sleep(4); r=post(18090,q,True); res["after_detect"]={k:r.get(k) for k in ("status","routed","total_s")}|{"body":r["body"][:160],"s_after_stop":round(time.time()-kt,1)}; log("after detect",res["after_detect"])
    t=time.time()
    while "fast" not in health().get("backends",[]) and time.time()-t<300: time.sleep(2)
    res["fast_up_after_stop_s"]=round(time.time()-kt); r=post(18090,q,True); res["on_fast"]={k:r.get(k) for k in ("status","routed","first_s","total_s")}; log("fast",res["fast_up_after_stop_s"],res["on_fast"])
    res["router_log"]=bench.sh("tail -6 ~/router.log; cat ~/cluster-auto.log")[1]
    bench.sh("tmux kill-session -t cluster; tmux kill-session -t router; pkill -x llama-server")
    # A: reasoning budget + streaming on Bonsai (Bastion only)
    REASON=[("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents? End with 'Answer: <number>'.","5"),
            ("If 3 machines make 3 widgets in 3 minutes, how many minutes do 100 machines need to make 100 widgets? End with 'Answer: <number>'.","3"),
            ("Alice is older than Bob. Bob is older than Carol. Dave is younger than Carol. Who is the second youngest? End with 'Answer: <name>'.","Carol")]
    import re
    for label,extra,think in (("think-unlimited","",True),("think-budget-256","--reasoning-budget 256",True),("think-off","",False)):
        os.environ["EXTRA"]=extra; os.environ["BUILD"]="native"; os.environ["RB2"]="1"
        bench.sh("pkill -x llama-server; tmux kill-session -t bench"); time.sleep(2)
        bench.bast_start("/home/matt/xboxai-rpc/models/bonsai-8b-q1_0.gguf",0,4096,"-"); ok,_=bench.bast_wait(300)
        rows=[]
        for qq,a in REASON:
            r=post(18099,{"messages":[{"role":"user","content":qq}],"max_tokens":2048,"temperature":0,"chat_template_kwargs":{"enable_thinking":think}},True)
            txt="".join(json.loads(l[5:]).get("choices",[{}])[0].get("delta",{}).get("content") or "" for l in r["body"].splitlines() if l.startswith("data: {"))
            rows.append({"ok":bool(re.search(r"Answer:\s*\**"+a+r"\b",txt)),"first_s":r["first_s"],"total_s":r["total_s"]})
        res[label]=rows; log(label,rows)
        if label=="think-off":
            for q2 in ("What is the capital of Australia?","Name three primary colours."):
                b={"messages":[{"role":"user","content":q2}],"max_tokens":128,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
                s,n=post(18099,b,True),post(18099,b,False); res.setdefault("streaming",[]).append({"q":q2,"stream_first_s":s["first_s"],"stream_total_s":s["total_s"],"nonstream_total_s":n["total_s"]})
            log("streaming",res["streaming"])
finally:
    bench.sh("pkill -x llama-server; tmux kill-session -t bench; tmux kill-session -t cluster; tmux kill-session -t router")
    json.dump(res,open(os.path.join(R,"e2e2.json"),"w"),indent=1); tun.kill()
