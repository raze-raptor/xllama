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
finally:
    bench.sh("pkill -x llama-server; tmux kill-session -t bench; tmux kill-session -t cluster; tmux kill-session -t router")
    json.dump(res,open(os.path.join(R,"e2e3.json"),"w"),indent=1); tun.kill()
