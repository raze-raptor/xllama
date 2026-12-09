# Per-token time split for the 35B holder: 200-token decode, CPU/GPU/net counters on each node. arg: tag
import sys,os,json,time,re,subprocess,threading,urllib.request; sys.path.insert(0,os.path.dirname(__file__)); import bench
TAG=sys.argv[1]
def ps(c): return subprocess.run(["powershell","-NoProfile","-Command",c],capture_output=True,text=True,timeout=60).stdout.strip()
def bast(): return list(map(int,bench.sh("p=$(pgrep -x llama-server); awk '{print $14+$15}' /proc/$p/stat; awk 'NR>2 && $1!~/lo:/ {r+=$2;t+=$10} END{print r; print t}' /proc/net/dev")[1].split()))
pcpu=lambda: float(ps("(Get-Process ggml-rpc-server).CPU"))
pid=ps("(Get-Process ggml-rpc-server).Id")
gpu=[]; stop=[False]
def gs():
    while not stop[0]:
        v=ps(f"((Get-Counter '\\GPU Engine(pid_{pid}_*)\\Utilization Percentage' -EA SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum).Sum")
        try: gpu.append(float(v))
        except: pass
wl0=len((bench.worker_log() or "").splitlines())
b0=bast(); c0=pcpu(); th=threading.Thread(target=gs); th.start(); t0=time.time()
body={"messages":[{"role":"user","content":bench.PROMPT}],"max_tokens":200,"temperature":0,"ignore_eos":True,"cache_prompt":False,"chat_template_kwargs":{"enable_thinking":False}}
tim=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18099/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900).read())["timings"]
T=time.time()-t0; stop[0]=True; th.join(); b1=bast(); c1=pcpu()
wl=(bench.worker_log() or "").splitlines()[wl0:]; prof=[l for l in wl if "prof graphs" in l]
n=tim["predicted_n"]; dec_s=tim["predicted_ms"]/1000; tok_ms=tim["predicted_ms"]/n
hz=100
r={"tag":TAG,"decode_tps":tim["predicted_per_second"],"ms_per_token":round(tok_ms,1),"prefill_tps":tim["prompt_per_second"],"prompt_n":tim["prompt_n"],
   "bastion_cpu_ms_per_token":round((b1[0]-b0[0])/hz*1000/(n+1),1),"bastion_cpu_threads_busy":round((b1[0]-b0[0])/hz/T,2),
   "net_rx_kb_per_token":round((b1[1]-b0[1])/1024/(n+1),1),"net_tx_kb_per_token":round((b1[2]-b0[2])/1024/(n+1),1),
   "pc_rpcserver_cpu_ms_per_token":round((c1-c0)*1000/(n+1),1),"pc_gpu_util_pct_mean":round(sum(gpu)/max(1,len(gpu)),1),"xbox_prof":prof[-3:]}
print(json.dumps(r,indent=1)); json.dump(r,open(os.path.join(bench.SP,"results",f"prof-{TAG}.json"),"w"),indent=1)
