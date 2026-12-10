# failover7.py <silent|stop|prefill> [router.py]: PC-local 9B behind the PC->Bastion reverse SSH tunnel; Bonsai (cluster.sh fast) on Bastion.
# silent: iptables DROP on Bastion for this tunnel's TCP connection only (its PC source port), both ways; auto-removed after 90 s.
# stop: kill the tunnel's ssh client (clean close). The PC side reconnects in a loop (ServerAlive 1 s x3, like a real always-on tunnel).
import sys,os,json,time,subprocess,threading,urllib.request; sys.path.insert(0,os.path.dirname(__file__)); import bench
CASE=sys.argv[1]; ROUTER=sys.argv[2] if len(sys.argv)>2 else "router.py"; TAG=sys.argv[3] if len(sys.argv)>3 else CASE
R=os.path.join(bench.SP,"results"); res={"case":CASE,"router":ROUTER}; PCIP="192.168.0.71"; RULES=[]
BIN=r"C:\Users\matt\Projects\tools\llama-vulkan-build\bin"; MODEL=r"C:\Users\matt\.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf"
def log(*a): print(time.strftime("%T"),*a,flush=True)
def health(port=18090,path="/health"):
    try: return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}{path}",timeout=10).read())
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
    except urllib.error.HTTPError as e: return {"status":e.code,"error":e.read()[:160].decode(),"end":time.time(),"s":round(time.time()-t,2)}
    except Exception as e: return {"status":None,"error":repr(e)[:160],"end":time.time(),"s":round(time.time()-t,2)}
tun={"p":None,"starts":[],"run":True}
def tunnel_loop():
    while tun["run"]:
        tun["p"]=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-o","ServerAliveInterval=1","-o","ServerAliveCountMax=3","-o","ExitOnForwardFailure=yes",
                                   "-R","50071:127.0.0.1:8098",f"matt@{bench.BAST}"],stderr=subprocess.DEVNULL); tun["starts"].append(time.time())
        tun["p"].wait(); time.sleep(1)
def srcport(pid):
    o=subprocess.run(["powershell","-NoProfile","-c",f"(Get-NetTCPConnection -OwningProcess {pid} -RemotePort 22 -State Established).LocalPort"],capture_output=True,text=True).stdout.split()
    return int(o[0])
def unblock(): bench.sh("; ".join(f"sudo -n iptables -D {r} 2>/dev/null" for r in RULES)+"; true")
srv=subprocess.Popen([os.path.join(BIN,"llama-server.exe"),"-m",MODEL,"-ngl","99","-c","16384","--host","127.0.0.1","--port","8098","--jinja"],cwd=BIN,stdout=open(os.path.join(R,f"pc9b-{TAG}.log"),"w"),stderr=subprocess.STDOUT)
cli=subprocess.Popen(["ssh","-i",bench.KEY,"-N","-L","18090:127.0.0.1:8090",f"matt@{bench.BAST}"])
try:
    t=time.time()
    while health(8098).get("status")!="ok" and time.time()-t<300: time.sleep(2)
    res["pc_load_s"]=round(time.time()-t); log("pc 9B up",res["pc_load_s"])
    subprocess.run(["scp","-q","-i",bench.KEY,os.path.join(bench.SP,ROUTER),f"matt@{bench.BAST}:router-test.py"],timeout=60)
    bench.sh("tmux kill-session -t router; tmux kill-session -t cluster; pkill -x llama-server; rm -f ~/cluster-state ~/cluster-srv.log; tmux new-session -d -s cluster '~/cluster.sh fast > ~/cluster-auto.log 2>&1'; tmux new-session -d -s router 'python3 ~/router-test.py 2> ~/router.log'")
    threading.Thread(target=tunnel_loop,daemon=True).start()
    t=time.time()
    while not {"pc","fast"}<=set(health().get("backends",[])) and time.time()-t<300: time.sleep(2)
    log("router up",health())
    res["warm"]={k:v for k,v in ask("What is 2+2? Answer with the number.",model="pc").items() if k!="end"}; log("warm",res["warm"])
    if CASE=="prefill":
        story=" ".join(f"Line {i}: the keeper logged wind, tide and {i%7} passing ships." for i in range(700))
        a=ask(story+"\nHow many lines are in the log above? Answer with the number, then one sentence.",n=120,model="pc")
        res["prefill"]={k:v for k,v in a.items() if k!="end"}; log("prefill",res["prefill"])
    else:
        out={}
        th=threading.Thread(target=lambda: out.update(ask("Write a 600-word story about a lighthouse keeper.",n=800))); th.start(); time.sleep(5)
        p=tun["p"]
        if CASE=="silent":
            lp=srcport(p.pid); res["tunnel_srcport"]=lp
            RULES[:]=[f"INPUT -s {PCIP} -p tcp --sport {lp} --dport 22 -j DROP", f"OUTPUT -d {PCIP} -p tcp --dport {lp} --sport 22 -j DROP"]
            T0=time.time(); bench.sh("; ".join(f"sudo -n iptables -I {r}" for r in RULES)+"; (sleep 90; "+"; ".join(f"sudo -n iptables -D {r}" for r in RULES)+") >/dev/null 2>&1 &")
        else: T0=time.time(); p.kill()
        res["inject_call_s"]=round(time.time()-T0,2); log(CASE,"fault injected")
        det=None
        while time.time()-T0<180:
            if "pc" not in health().get("backends",[]): det=round(time.time()-T0,2); break
            time.sleep(0.25)
        res["fault_to_router_detect_s"]=det; log("router stops routing to pc after",det)
        th.join(timeout=300); out["fault_to_end_s"]=round(out.get("end",time.time())-T0,2); res["inflight"]={k:v for k,v in out.items() if k!="end"}; log("in-flight",res["inflight"])
        first_ok=None; tries=[]
        while time.time()-T0<200:
            a=ask("What is 2+2? Answer with the number."); tries.append({k:a.get(k) for k in ("status","routed","s","error")}|{"t":round(a["end"]-T0,2)})
            if a["status"]==200 and not a["error"] and "4" in a.get("text",""): first_ok=dict(a,t=round(a["end"]-T0,2)); break
            time.sleep(0.5)
        res["fault_to_first_good_fallback_s"]=first_ok and first_ok["t"]; res["fallback_answer"]=first_ok and {k:first_ok[k] for k in ("routed","text","s","ttft")}
        res["attempts"]=tries; log("first good fallback",res["fault_to_first_good_fallback_s"],res["fallback_answer"],"attempts",len(tries))
        back=None; back_ok=None
        while time.time()-T0<200:
            if "pc" in health().get("backends",[]):
                back=back or round(time.time()-T0,2)
                a=ask("What is 2+2? Answer with the number.")
                if a.get("routed")=="pc" and "4" in a.get("text",""): back_ok=round(a["end"]-T0,2); break
            time.sleep(0.5)
        res["fault_to_pc_listed_again_s"]=back; res["fault_to_pc_answer_again_s"]=back_ok; log("pc back in router",back,"answering",back_ok)
        res["routed_to_pc_while_down"]=sum(1 for x in tries if x["routed"]=="pc")
    time.sleep(10)
    res["tunnel_starts_after_first"]=[round(s-tun["starts"][0],2) for s in tun["starts"][1:]]
    res["router_log"]=bench.sh("grep -v 'GET /health' ~/router.log | tail -15")[1]; print(res["router_log"])
    res["stale_session_kills"]=res["router_log"].count("stale session")
finally:
    tun["run"]=False; unblock()
    bench.sh("tmux kill-session -t cluster; tmux kill-session -t router; pkill -x llama-server; rm -f ~/router-test.py")
    for x in (tun["p"],cli,srv):
        try: x.kill()
        except Exception: pass
    json.dump(res,open(os.path.join(R,f"failover7-{TAG}.json"),"w"),indent=1)
