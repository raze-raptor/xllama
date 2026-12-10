#!/usr/bin/env python3
# Overnight split-inference benchmark orchestrator (PC-side master).
# Switches Xbox worker D3D12/CPU mode (WDP), drives bastion llama-server (ssh),
# runs warm measured completions, samples peak RSS/swap (bastion) + WorkingSet (Xbox).
import sys, ssl, socket, hashlib, os, json, time, importlib, urllib.parse, base64, subprocess, statistics

SP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"C:\Users\matt\Projects\XboxAI-Bench\scripts")
import wdp
XBOX="192.168.0.141"; BAST="192.168.0.43"
KEY=r"C:\Users\matt\.ssh\id_ed25519_bastion"
WK=os.environ.get("WK","XboxAI.RpcWorker_0.1.0.15_x64__w29h7rqz05h8e")
AUMID="XboxAI.RpcWorker_w29h7rqz05h8e!App"
WK_K=base64.b64encode(WK.encode()).decode(); WK_A=base64.b64encode(AUMID.encode()).decode()
RESDIR=os.path.join(SP,"results"); os.makedirs(RESDIR,exist_ok=True)

def repin():
    ctx=ssl.create_default_context();ctx.check_hostname=False;ctx.verify_mode=ssl.CERT_NONE
    with socket.create_connection((XBOX,11443),timeout=6) as s:
        with ctx.wrap_socket(s,server_hostname=XBOX) as ss: der=ss.getpeercert(True)
    p=os.path.join(os.environ["APPDATA"],"DevLink","console.json")
    prof=json.load(open(p,encoding="utf-8-sig"));prof["TrustedThumbprint"]=hashlib.sha256(der).hexdigest().upper()
    json.dump(prof,open(p,"w",encoding="utf-8"),indent=2);importlib.reload(wdp)
def req(*a,**k):
    for _ in range(8):
        try: return wdp.request(*a,**k)
        except ssl.SSLError: repin();time.sleep(1)
        except Exception: time.sleep(2)
    return wdp.request(*a,**k)
def sh(cmd,timeout=60):
    r=subprocess.run(["ssh","-i",KEY,"-o","ConnectTimeout=10",f"matt@{BAST}",cmd],
                     capture_output=True,text=True,timeout=timeout)
    return r.returncode,r.stdout.strip(),r.stderr.strip()

def worker_mem_mb():
    try:
        s,b=req('GET','api/resourcemanager/processes',timeout=12)
        for p in json.loads(b).get('Processes',[]):
            if 'rpcworker' in str(p.get('ImageName','')).lower():
                return p.get('WorkingSetSize',0)/2**20
    except Exception: pass
    return 0.0
def worker_stop(): req('DELETE','api/taskmanager/app?package='+urllib.parse.quote(WK_K),timeout=60)
def worker_launch(): return req('POST',f'api/taskmanager/app?appid={urllib.parse.quote(WK_A)}&package={urllib.parse.quote(WK_K)}',timeout=60)[0]
def worker_set_mode(mode):
    # mode in {d3d12,cpu}; push cfg (needs LocalState: worker launched once already) then relaunch
    cfg=f"endpoint={XBOX}:50052\nbudget_mb=4500\nallow={BAST}\nthreads=6\ndevice={mode}\ngpu_weights_mb={os.environ.get('XGPU_MB','3300')}\n" + "".join(kv+"\n" for kv in os.environ.get("XCFG","").split(";") if kv)
    path=os.path.join(SP,f"cfg-{mode}.cfg"); open(path,"w",newline="\n").write(cfg)
    worker_stop(); time.sleep(3)
    wdp.PFN_FULL=WK
    ok=False
    for _ in range(4):
        try: wdp.put(path,name="rpcworker.cfg"); ok=True; break   # MUST overwrite the file the worker reads
        except Exception as e: time.sleep(2)
    if not ok: # LocalState missing: launch to create, then push
        worker_launch(); time.sleep(6); worker_stop(); time.sleep(3)
        wdp.put(path,name="rpcworker.cfg")
    worker_launch(); time.sleep(8)
    return port_open(XBOX,50052)
def worker_log():
    wdp.PFN_FULL=WK
    for _ in range(4):
        try: return wdp.get("rpcworker.log").decode("utf-8","replace")
        except Exception: time.sleep(2)
    return ""
def port_open(host,port):
    s=socket.socket();s.settimeout(3);r=s.connect_ex((host,port))==0;s.close();return r

def bast_start(model,ngl,ctx,endpoint):
    sh("pkill -9 -x llama-server; tmux kill-session -t bench 2>/dev/null; rm -f ~/bench-srv.log")
    time.sleep(2)
    ep = endpoint if endpoint else ""
    if os.environ.get("RB2"):   # new launcher: BUILD + extra llama-server args
        ep2 = ep if ep else "-"
        cmd=f"tmux new-session -d -s bench 'BUILD={os.environ.get('BUILD','native')} ~/run-bench2.sh {model} {ngl} {ctx} {ep2} {os.environ.get('EXTRA','')} > ~/bench-srv.log 2>&1'"
    else:
        cmd=f"tmux new-session -d -s bench '~/run-bench.sh {model} {ngl} {ctx} {ep} > ~/bench-srv.log 2>&1'"
    subprocess.run(["ssh","-i",KEY,f"matt@{BAST}",cmd],capture_output=True,text=True,timeout=30)
def bast_wait(timeout_s):
    t0=time.time()
    while time.time()-t0<timeout_s:
        rc,out,_=sh('curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8099/health',timeout=15)
        if out=="200": return True, time.time()-t0
        # detect hard fail
        rc,tail,_=sh("tail -3 ~/bench-srv.log 2>/dev/null",timeout=15)
        if "exiting due to" in tail or "couldn't bind" in tail: return False, tail
        time.sleep(5)
    return False,"timeout"
def bast_rss_swap():
    rc,out,_=sh("P=$(pgrep -f 'llama-server'|head -1); R=$(awk '/VmRSS/{print $2}' /proc/$P/status 2>/dev/null); S=$(free -m|awk '/Swap/{print $3}'); echo \"${R:-0} ${S:-0}\"",timeout=15)
    try:
        r,s=out.split(); return int(r)/1024.0, int(s)  # RSS MiB, swap used MiB
    except Exception: return 0.0,0

PROMPT="List the first 12 prime numbers, then explain in two or three sentences what makes a number prime and why 1 is not considered prime."
def upload_body(n_predict=200, ignore_eos=True, cache=False):
    body=json.dumps({"messages":[{"role":"user","content":PROMPT}],
                     "n_predict":n_predict,"temperature":0,"seed":1,
                     "ignore_eos":ignore_eos,"cache_prompt":cache})
    # write body to bastion via ssh stdin (no inline quoting)
    r=subprocess.run(["ssh","-i",KEY,f"matt@{BAST}","cat > ~/bench-req.json"],
                     input=body,capture_output=True,text=True,timeout=30)
    return r.returncode==0
def run_once(cap=500):
    # body already uploaded as ~/bench-req.json; run curl in tmux, poll done, sample mem
    sh("rm -f ~/bench-resp.json ~/bench-done; tmux kill-session -t req 2>/dev/null",timeout=15)
    subprocess.run(["ssh","-i",KEY,f"matt@{BAST}",
        "tmux new-session -d -s req 'curl -s http://127.0.0.1:8099/v1/chat/completions "
        "-H \"Content-Type: application/json\" --data-binary @$HOME/bench-req.json "
        "-o $HOME/bench-resp.json; touch $HOME/bench-done'"],
        capture_output=True,text=True,timeout=30)
    peak_rss=0.0; peak_swap=0; peak_ws=worker_mem_mb()
    t0=time.time()
    while time.time()-t0<cap:
        rc,out,_=sh("test -f ~/bench-done && echo done",timeout=15)
        r,s=bast_rss_swap(); peak_rss=max(peak_rss,r); peak_swap=max(peak_swap,s)
        ws=worker_mem_mb(); peak_ws=max(peak_ws,ws)
        if out=="done": break
        time.sleep(2)
    rc,js,_=sh("cat ~/bench-resp.json",timeout=20)
    try: d=json.loads(js)
    except Exception: return {"error":("empty/timeout" if not js else js[:200])}
    t=d.get("timings",{}); m=d["choices"][0]["message"]
    return {"content":m.get("content"),"reasoning":(m.get("reasoning_content") or "")[:200],
            "finish":d["choices"][0].get("finish_reason"),
            "predicted_n":t.get("predicted_n"),"decode_tps":t.get("predicted_per_second"),
            "prompt_n":t.get("prompt_n"),"ttft_ms":t.get("prompt_ms"),
            "peak_rss_mib":round(peak_rss,0),"peak_swap_mib":peak_swap,"peak_ws_mib":round(peak_ws,0)}
def shq(s):  # single-quote for shell
    return "'"+s.replace("'","'\\''")+"'"

def bench_config(name, model, ngl, ctx, mode):
    # mode: 'none' (bastion-only, stop worker), 'cpu', 'd3d12'
    print(f"\n=== {name} === model={os.path.basename(model)} ngl={ngl} ctx={ctx} mode={mode}",flush=True)
    endpoint=None
    if mode=="none":
        worker_stop(); time.sleep(2)
    else:
        if not worker_set_mode(mode):
            return {"name":name,"error":"worker not listening after set_mode "+mode}
        endpoint=f"{XBOX}:50052"
    bast_start(model,ngl,ctx,endpoint)
    ok,info=bast_wait(240)
    if not ok:
        return {"name":name,"error":f"server not ready: {info}"}
    load_s=info
    upload_body()
    # warmup
    run_once()
    runs=[run_once() for _ in range(3)]
    errs=[r for r in runs if "error" in r]
    if errs: return {"name":name,"error":"run errors","detail":errs[0]}
    dec=[r["decode_tps"] for r in runs]; ttft=[r["ttft_ms"] for r in runs]
    rss=[r["peak_rss_mib"] for r in runs]; ws=[r["peak_ws_mib"] for r in runs]; sw=[r["peak_swap_mib"] for r in runs]
    log=""
    if mode!="none":
        worker_stop(); time.sleep(3)   # release log lock so we can read matmul counts
        log=worker_log()
    toks=[l for l in log.splitlines() if "token=" in l]; reps=[l for l in log.splitlines() if "repack #" in l]
    res={"name":name,"model":os.path.basename(model),"ngl":ngl,"ctx":ctx,"mode":mode,
         "load_s":round(load_s,1),
         "decode_tps_med":round(statistics.median(dec),3),"decode_tps_all":[round(x,3) for x in dec],
         "ttft_ms_med":round(statistics.median(ttft),1),"ttft_ms_all":[round(x,1) for x in ttft],
         "peak_rss_mib":max(rss),"peak_swap_mib":max(sw),"peak_ws_mib":max(ws),
         "predicted_n":runs[0]["predicted_n"],
         "worker_repacks":len(reps),"last_token_line":(toks[-1] if toks else None)}
    # save incrementally
    open(os.path.join(RESDIR,f"{name}.json"),"w").write(json.dumps({"summary":res,"runs":runs},indent=2))
    print(json.dumps(res,indent=2),flush=True)
    return res

if __name__=="__main__":
    repin()
    print("configs via import; call bench_config()",flush=True)
