# Phase-tagged measurement: Bastion paging (1 s, on-box sampler) + Xbox WS + worker profile.
import sys,os,json,time,threading,statistics,base64,urllib.parse
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench, correctness
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"; EP=f"{bench.XBOX}:50052"
Q4=os.environ.get("QMODEL",Q4); EP=os.environ.get("QEP",EP); CTX=int(os.environ.get("QCTX","4096"))
tag=sys.argv[1]; ngl=int(sys.argv[2]); mode=sys.argv[3] if len(sys.argv)>3 else "d3d12"
extra_env=sys.argv[4] if len(sys.argv)>4 else ""   # e.g. "--no-mmap" appended via run-bench env
STOCK="GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14"
try: bench.req('DELETE','api/taskmanager/app?package='+urllib.parse.quote(base64.b64encode(STOCK.encode()).decode()),timeout=60)
except Exception as e: print("stock",e)
SAMP=r'''while true; do P=$(pgrep -x llama-server|head -1); R=0; MF=0; [ -n "$P" ] && R=$(awk '/VmRSS/{print $2}' /proc/$P/status) && MF=$(awk '{print $12}' /proc/$P/stat); echo "$(date +%s.%N) $(awk '/MemAvailable/{a=$2}/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print a, t-f}' /proc/meminfo) $(awk '/^pswpin/{i=$2}/^pswpout/{o=$2}/^pgmajfault/{m=$2}END{print i,o,m}' /proc/vmstat) ${R:-0} ${MF:-0}"; sleep 1; done'''
bench.sh("tmux kill-session -t vm 2>/dev/null; rm -f ~/vm.log ~/vm-marks.log")
open(os.path.join(bench.SP,"vm_sampler.sh"),"w",newline="\n").write(SAMP+"\n")
import subprocess
subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}","cat > ~/vm-sampler.sh"],input=SAMP.encode()+b"\n",timeout=30)
bench.sh("tmux new-session -d -s vm 'bash ~/vm-sampler.sh > ~/vm.log'")
def mark(s): bench.sh(f"echo \"$(date +%s.%N) {s}\" >> ~/vm-marks.log")
xws=[]; stop=[False]
def xs():
    while not stop[0]:
        try: xws.append((time.time(),bench.worker_mem_mb()))
        except Exception: pass
        time.sleep(3)
th=threading.Thread(target=xs,daemon=True); th.start()
mark("idle"); time.sleep(10)
bench.worker_stop(); time.sleep(3)
if not bench.worker_set_mode(mode): print("worker not listening"); sys.exit(1)
mark("load"); bench.bast_start(Q4,ngl,CTX,EP if mode!="none" else None); ok,load_s=bench.bast_wait(int(os.environ.get("QWAIT","400")))
print("server",ok,load_s,flush=True)
if not ok: sys.exit(1)
mark("loaded"); time.sleep(10); bench.upload_body()
runs=[]
for i in range(4):
    mark(f"req{i}"); r=bench.run_once(); runs.append(r); mark(f"req{i}_end")
    print(i, {k:r.get(k) for k in ("decode_tps","ttft_ms","predicted_n","peak_ws_mib","error")},flush=True)
mark("end"); time.sleep(5); stop[0]=True
srvlog=bench.sh("grep -iE \"accept|draft|spec|n_drafted\" ~/bench-srv.log | tail -40",timeout=30)[1]; open(os.path.join(bench.SP,"results",f"measure-{tag}-srv.log"),"w").write(bench.sh("cat ~/bench-srv.log",timeout=60)[1])
vm=bench.sh("cat ~/vm.log",timeout=60)[1]; mk=bench.sh("cat ~/vm-marks.log")[1]
bench.sh("tmux kill-session -t vm")
bench.worker_stop(); time.sleep(3); wl=bench.worker_log(); s=wl.rfind('[rpcworker] start')
prof=[l for l in wl[s:].splitlines() if '] prof ' in l]
# phase analysis
rows=[list(map(float,l.split())) for l in vm.splitlines() if len(l.split())==8]
marks=[(float(l.split()[0]),l.split()[1]) for l in mk.splitlines() if l.strip()]
def window(a,b):
    W=[r for r in rows if a<=r[0]<b]
    if len(W)<2: return None
    dt=W[-1][0]-W[0][0]
    return {"secs":round(dt,1),"min_avail_mib":round(min(r[1] for r in W)/1024),"max_swap_used_mib":round(max(r[2] for r in W)/1024),
            "swapin_mib_s":round((W[-1][3]-W[0][3])*4/1024/dt,2),"swapout_mib_s":round((W[-1][4]-W[0][4])*4/1024/dt,2),
            "majflt_sys_per_s":round((W[-1][5]-W[0][5])/dt,1),"majflt_srv_per_s":round((W[-1][7]-W[0][7])/dt,1) if W[0][7] else None,
            "peak_srv_rss_mib":round(max(r[6] for r in W)/1024)}
M=dict((n,t) for t,n in marks)
ph={"idle":window(M["idle"],M["load"]),"load":window(M["load"],M["loaded"]),"warmup_req":window(M["req0"],M["req0_end"])}
# warm requests split into prefill / decode by ttft
pf=[];dc=[]
for i in (1,2,3):
    a,b=M[f"req{i}"],M[f"req{i}_end"]; t=runs[i].get("ttft_ms") or 0
    # request starts ~1-2 s after mark (ssh); prefill ~ first ttft seconds
    pf.append(window(a,a+2+t/1000)); dc.append(window(a+3+t/1000,b))
ph["warm_prefill"]=pf; ph["warm_decode"]=dc
wr=runs[1:]
res={"tag":tag,"ngl":ngl,"mode":mode,"load_s":round(load_s,1),
     "decode_tps_all":[r.get("decode_tps") for r in wr],"decode_tps_med":statistics.median([r["decode_tps"] for r in wr]),
     "ttft_ms_all":[r.get("ttft_ms") for r in wr],"ttft_ms_med":statistics.median([r["ttft_ms"] for r in wr]),
     "xbox_peak_ws_mib":max([w for _,w in xws] or [0]),"phases":ph,"worker_prof":prof[-12:],"srv_spec":srvlog.splitlines()[-12:],"env":{k:os.environ.get(k) for k in ("RB2","BUILD","EXTRA","XGPU_MB")},"runs":runs}
json.dump(res,open(os.path.join(bench.SP,"results",f"measure-{tag}.json"),"w"),indent=2)
open(os.path.join(bench.SP,"results",f"measure-{tag}-vm.log"),"w").write(vm); open(os.path.join(bench.SP,"results",f"measure-{tag}-marks.log"),"w").write(mk)
open(os.path.join(bench.SP,"results",f"measure-{tag}-worker.log"),"w").write(wl[s:])
print(json.dumps({k:v for k,v in res.items() if k!="runs"},indent=1),flush=True)
