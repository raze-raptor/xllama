import sys,base64,urllib.parse,json,os,time,subprocess
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"
RES=r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad\results"
KEY=bench.KEY
# stop stock so worker owns the Game slot
STOCK="GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14"
try: bench.req('DELETE','api/taskmanager/app?package='+urllib.parse.quote(base64.b64encode(STOCK.encode()).decode()),timeout=60); print("stopped stock",flush=True); time.sleep(3)
except Exception as e: print("stock stop",repr(e),flush=True)
def fulllog():
    return subprocess.run(["ssh","-i",KEY,f"matt@{bench.BAST}","cat ~/bench-srv.log"],capture_output=True,text=True,timeout=30).stdout
res=[]
for name,ngl,ctx in [("q4-d3d12-ngl20-c2k-MATCH",20,2048),("q4-d3d12-ngl19-c4k-MATCH",19,4096)]:
    try: r=bench.bench_config(name,Q4,ngl,ctx,"d3d12")
    except Exception as e: r={"name":name,"error":"exc "+repr(e)}
    if "error" in r:
        log=fulllog()
        keep=[l for l in log.splitlines() if any(s in l.lower() for s in ["buffer","alloc","failed","unable","refus","rpc0","kv cache","mib","gib","create_context","weights"])]
        r["bast_alloc_lines"]=keep[-15:]
        try: r["worker_tail"]=[l for l in bench.worker_log().splitlines()[-20:] if any(s in l.lower() for s in ["budget","refus","alloc","buffer","d3d12","weights","repack","error"])]
        except Exception: r["worker_tail"]=[]
        print(f"\n[{name}] FAILED: {r['error']}\n  BASTION:",*[('\n   '+l) for l in r['bast_alloc_lines']],"\n  WORKER:",*[('\n   '+l) for l in r['worker_tail']],flush=True)
    else:
        print(f"\n[{name}] LOADED -> {r['decode_tps_med']} tok/s rss {r['peak_rss_mib']}/swap {r['peak_swap_mib']} ws {r['peak_ws_mib']} | {r.get('last_token_line')}",flush=True)
    res.append(r); open(os.path.join(RES,"d3d12match.json"),"w").write(json.dumps(res,indent=2))
print("\n=== D3D12 MATCH DONE ===",flush=True)
