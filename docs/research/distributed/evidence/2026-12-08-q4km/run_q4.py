import sys,base64,urllib.parse,json,os,time
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"
RES=r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad\results"
# stop stock xllama so the worker owns the Game memory slot
STOCK="GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14"
try:
    bench.req('DELETE','api/taskmanager/app?package='+urllib.parse.quote(base64.b64encode(STOCK.encode()).decode()),timeout=60)
    print("stopped stock xllama",flush=True); time.sleep(3)
except Exception as e: print("stock stop:",repr(e),flush=True)

def logtail():
    try: return "\n".join(bench.worker_log().splitlines()[-25:])
    except Exception as e: return "logtail err "+repr(e)

results=[]
for name,ngl,mode in [("q4-cpu-ngl20",20,"cpu"),("q4-d3d12-ngl20",20,"d3d12")]:
    try:
        r=bench.bench_config(name,Q4,ngl,4096,mode)
    except Exception as e:
        r={"name":name,"error":"exc "+repr(e)}
    if "error" in r:
        r["worker_logtail"]=logtail()
        print(f"[{name}] FAILED: {r['error']}\n--- worker log tail ---\n{r['worker_logtail']}",flush=True)
    results.append(r)
    open(os.path.join(RES,"q4.json"),"w").write(json.dumps(results,indent=2))
print("\n=== Q4 DONE ===",flush=True)
for r in results:
    if "decode_tps_med" in r: print(r["name"],"->",r["decode_tps_med"],"tok/s | load",r.get("load_s"),"s | rss",r["peak_rss_mib"],"swap",r["peak_swap_mib"],"ws",r["peak_ws_mib"],"| repacks",r.get("worker_repacks"),"|",r.get("last_token_line"),flush=True)
    else: print(r["name"],"-> ERR:",r.get("error"),flush=True)
