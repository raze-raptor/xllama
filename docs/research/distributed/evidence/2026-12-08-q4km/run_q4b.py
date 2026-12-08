import sys,json,os
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"
RES=r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad\results"
CFG=[("q4-cpu-ngl19-c4k",19,4096,"cpu"),
     ("q4-cpu-ngl20-c2k",20,2048,"cpu"),
     ("q4-d3d12-ngl10-c2k",10,2048,"d3d12")]  # Q4_K is D3D12-supported; ngl10 = max that fits repack; expect bastion paging
res=[]
for name,ngl,ctx,mode in CFG:
    try: r=bench.bench_config(name,Q4,ngl,ctx,mode)
    except Exception as e: r={"name":name,"error":"exc "+repr(e)}
    if "error" in r:
        try: r["wlog"]="\n".join(bench.worker_log().splitlines()[-12:])
        except Exception: pass
        print(f"[{name}] ERR {r['error']}",flush=True)
    res.append(r); open(os.path.join(RES,"q4b.json"),"w").write(json.dumps(res,indent=2))
print("\n=== Q4B DONE ===",flush=True)
for r in res:
    if "decode_tps_med" in r: print(r["name"],"->",r["decode_tps_med"],"tok/s | load",r.get("load_s"),"| rss",r["peak_rss_mib"],"swap",r["peak_swap_mib"],"ws",r["peak_ws_mib"],"| repacks",r.get("worker_repacks"),"|",r.get("last_token_line"),flush=True)
    else: print(r["name"],"-> ERR:",str(r.get("error"))[:90],flush=True)
