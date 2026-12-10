# failover6.py <silent|stop|prefill>: fault injection under q14 while streaming; times from T0 (fault injected).
# silent: iptables DROP on Bastion for the Xbox RPC port only (both ways), socket stays open; auto-removed after 90 s.
import sys,os,json,time,subprocess,threading,urllib.request; sys.path.insert(0,os.path.dirname(__file__)); import bench
CASE=sys.argv[1]; R=os.path.join(bench.SP,"results"); res={"case":CASE}
X="192.168.0.141"; RULES=[f"OUTPUT -d {X} -p tcp --dport 50052 -j DROP", f"INPUT -s {X} -p tcp --sport 50052 -j DROP"]
def log(*a): print(time.strftime("%T"),*a,flush=True)
def health():
    try: return json.loads(urllib.request.urlopen("http://127.0.0.1:18090/health",timeout=5).read())
    except urllib.error.HTTPError as e: return json.loads(e.read())
    except Exception as e: return {"err":repr(e)}
def ask(q,n=32,model="auto"):
    b={"model":model,"messages":[{"role":"user","content":q}],"max_tokens":n,"temperature":0,"stream":True}
    t=time.time(); txt=""; err=None; ft=None
    try:
        r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18090/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600)
        for l in r:
            l=l.decode(errors="replace").strip()
            if not l.startswith("data: {"): continue
            j=json.loads(l[5:])
            if "error" in j: err=j["error"]; break
            c=j.get("choices",[{}])[0].get("delta",{}).get("content") or ""
            if c and ft is None: ft=round(time.time()-t,2)
            txt+=c
        return {"status":r.status,"routed":r.headers.get("X-Routed-To"),"text":txt[:80],"chars":len(txt),"error":err,"ttft":ft,"end":time.time(),"s":round(time.time()-t,2)}
    except urllib.error.HTTPError as e: return {"status":e.code,"error":e.read()[:120].decode(),"end":time.time(),"s":round(time.time()-t,2)}
    except Exception as e: return {"status":None,"error":repr(e)[:120],"end":time.time(),"s":round(time.time()-t,2)}
def unblock(): bench.sh("; ".join(f"sudo -n iptables -D {r} 2>/dev/null" for r in RULES)+"; true")
tun=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-L","18090:127.0.0.1:8090",f"matt@{bench.BAST}"]); time.sleep(3)
try:
    unblock(); bench.worker_set_mode("d3d12"); time.sleep(3)
    bench.sh("tmux kill-session -t router; tmux kill-session -t cluster; pkill -x llama-server; rm -f ~/cluster-srv.log ~/cluster-state; tmux new-session -d -s router 'python3 ~/router.py 2> ~/router.log'; tmux new-session -d -s cluster '~/cluster.sh auto > ~/cluster-auto.log 2>&1'")
    t=time.time()
    while "q14" not in health().get("backends",[]) and time.time()-t<900: time.sleep(3)
    res["q14_load_s"]=round(time.time()-t); log("q14 up",res["q14_load_s"])
    res["warm"]={k:v for k,v in ask("What is 2+2? Answer with the number.").items() if k!="end"}; log("warm",res["warm"])
    if CASE=="prefill":
        story=" ".join(f"Line {i}: the keeper logged wind, tide and {i%7} passing ships." for i in range(230))
        a=ask(story+"\nHow many lines are in the log above? Then summarise it in one sentence.",n=200,model="q14")
        res["prefill"]={k:v for k,v in a.items() if k!="end"}; log("prefill",res["prefill"])
        res["prompt_tokens_est"]=len(story)//4
    else:
        out={}
        th=threading.Thread(target=lambda: out.update(ask("Write a 300-word story about a lighthouse keeper.",n=400))); th.start(); time.sleep(10)
        T0=time.time()
        if CASE=="silent":
            bench.sh("; ".join(f"sudo -n iptables -I {r}" for r in RULES)+f"; (sleep 90; "+"; ".join(f"sudo -n iptables -D {r}" for r in RULES)+") >/dev/null 2>&1 &")
        else: bench.worker_stop()
        res["inject_call_s"]=round(time.time()-T0,2); log(CASE,"fault injected")
        det=None; routed_during=[]
        while time.time()-T0<180:
            if "q14" not in health().get("backends",[]): det=round(time.time()-T0,2); break
            time.sleep(0.25)
        res["fault_to_router_detect_s"]=det; log("router stops routing to q14 after",det)
        th.join(timeout=300); out["fault_to_end_s"]=round(out.get("end",time.time())-T0,2); res["inflight"]={k:v for k,v in out.items() if k!="end"}; log("in-flight",res["inflight"])
        first_ok=None; tries=[]
        while time.time()-T0<300:
            a=ask("What is 2+2? Answer with the number."); tries.append({k:a.get(k) for k in ("status","routed","s","error")}|{"t":round(a["end"]-T0,2)})
            if a["status"]==200 and not a["error"] and "4" in a.get("text",""): first_ok=dict(a,t=round(a["end"]-T0,2)); break
            time.sleep(1)
        res["fault_to_first_good_fallback_s"]=first_ok and first_ok["t"]; res["fallback_answer"]=first_ok and {k:first_ok[k] for k in ("routed","text","s","ttft")}
        res["attempts"]=tries; res["routed_to_q14_after_detect"]=sum(1 for x in tries if x["routed"]=="q14")
        log("first good fallback",res["fault_to_first_good_fallback_s"],res["fallback_answer"],"attempts",len(tries))
    time.sleep(15)  # let a second spurious relaunch show up if there is one
    res["cluster_log"]=bench.sh("cat ~/cluster-auto.log; tail -6 ~/router.log")[1]; print(res["cluster_log"])
    res["relaunches"]=res["cluster_log"].count("relaunching")
finally:
    unblock(); bench.sh("tmux kill-session -t cluster; tmux kill-session -t router; pkill -x llama-server; rm -f ~/cluster-state")
    json.dump(res,open(os.path.join(R,f"failover6-{CASE}.json"),"w"),indent=1); tun.kill()
