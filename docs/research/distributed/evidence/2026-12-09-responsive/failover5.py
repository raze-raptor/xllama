# Stop the Xbox worker mid-request under q14; time loss->detection, loss->error, loss->first good fallback answer.
import sys,os,json,time,subprocess,threading,urllib.request; sys.path.insert(0,os.path.dirname(__file__)); import bench
R=os.path.join(bench.SP,"results"); res={}
def log(*a): print(time.strftime("%T"),*a,flush=True)
def health():
    try: return json.loads(urllib.request.urlopen("http://127.0.0.1:18090/health",timeout=5).read())
    except urllib.error.HTTPError as e: return json.loads(e.read())
    except Exception as e: return {"err":repr(e)}
def ask(q,n=32):
    b={"model":"auto","messages":[{"role":"user","content":q}],"max_tokens":n,"temperature":0,"stream":True}
    t=time.time(); txt=""; err=None
    try:
        r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18090/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600)
        for l in r:
            l=l.decode(errors="replace").strip()
            if not l.startswith("data: {"): continue
            j=json.loads(l[5:])
            if "error" in j: err=j["error"]; break
            txt+=j.get("choices",[{}])[0].get("delta",{}).get("content") or ""
        return {"status":r.status,"routed":r.headers.get("X-Routed-To"),"text":txt[:80],"error":err,"end":time.time(),"s":round(time.time()-t,2)}
    except urllib.error.HTTPError as e: return {"status":e.code,"error":e.read()[:120].decode(),"end":time.time(),"s":round(time.time()-t,2)}
    except Exception as e: return {"status":None,"error":repr(e)[:120],"end":time.time(),"s":round(time.time()-t,2)}
tun=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-L","18090:127.0.0.1:8090",f"matt@{bench.BAST}"]); time.sleep(3)
try:
    bench.worker_set_mode("d3d12"); time.sleep(3)
    bench.sh("tmux kill-session -t router; tmux kill-session -t cluster; pkill -x llama-server; rm -f ~/cluster-srv.log ~/cluster-state; tmux new-session -d -s router 'python3 ~/router.py 2> ~/router.log'; tmux new-session -d -s cluster '~/cluster.sh auto > ~/cluster-auto.log 2>&1'")
    t=time.time()
    while "q14" not in health().get("backends",[]) and time.time()-t<900: time.sleep(3)
    res["q14_load_s"]=round(time.time()-t); log("q14 up",res["q14_load_s"])
    res["warm"]=ask("What is 2+2? Answer with the number."); log("warm",res["warm"])
    out={}
    th=threading.Thread(target=lambda: out.update(ask("Write a 300-word story about a lighthouse keeper.",n=400))); th.start(); time.sleep(10)
    T0=time.time(); bench.worker_stop(); res["worker_stop_call_s"]=round(time.time()-T0,2); log("Xbox worker stop issued")
    det=None
    while time.time()-T0<120:
        if "q14" not in health().get("backends",[]): det=round(time.time()-T0,2); break
        time.sleep(0.25)
    res["loss_to_router_detect_s"]=det; log("router stops routing to q14 after",det)
    th.join(timeout=300); out["loss_to_end_s"]=round(out.get("end",time.time())-T0,2); res["inflight"]={k:v for k,v in out.items() if k!="end"}; log("in-flight",res["inflight"])
    first_ok=None; tries=[]
    while time.time()-T0<300:
        a=ask("What is 2+2? Answer with the number."); tries.append({k:a[k] for k in ("status","routed","s") if k in a}|{"t":round(a["end"]-T0,2)})
        if a["status"]==200 and not a["error"] and a["text"]: first_ok=dict(a,t=round(a["end"]-T0,2)); break
        time.sleep(1)
    res["loss_to_first_good_fallback_s"]=first_ok and first_ok["t"]; res["fallback_answer"]=first_ok and {k:first_ok[k] for k in ("routed","text","s")}; res["attempts"]=len(tries); res["first_attempts"]=tries[:3]
    log("first good fallback",res["loss_to_first_good_fallback_s"],res["fallback_answer"],"attempts",len(tries))
    res["cluster_log"]=bench.sh("cat ~/cluster-auto.log; tail -4 ~/router.log")[1]; print(res["cluster_log"])
finally:
    bench.sh("tmux kill-session -t cluster; tmux kill-session -t router; pkill -x llama-server")
    json.dump(res,open(os.path.join(R,"failover5.json"),"w"),indent=1); tun.kill()
