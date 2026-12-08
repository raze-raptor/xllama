# Q4_K_M 14B at -ngl 19 / 4K: fixed D3D12 worker (0.1.0.9) vs CPU, matched; memory sampled through load + generation.
import sys,os,json,time,threading,base64,urllib.parse
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench, correctness
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"; EP=f"{bench.XBOX}:50052"
RES=os.path.join(bench.SP,"results")
STOCK="GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14"
try: bench.req('DELETE','api/taskmanager/app?package='+urllib.parse.quote(base64.b64encode(STOCK.encode()).decode()),timeout=60)
except Exception as e: print("stock",e)
class Sampler:
    def __init__(s): s.rows=[]; s.stop=False; s.t0=time.time(); s.th=threading.Thread(target=s.run,daemon=True); s.th.start()
    def run(s):
        while not s.stop:
            try:
                r,sw=bench.bast_rss_swap(); ws=bench.worker_mem_mb()
                s.rows.append((round(time.time()-s.t0,1),round(r),sw,round(ws)))
            except Exception: pass
            time.sleep(3)
    def done(s): s.stop=True; s.th.join(timeout=20); return s.rows
def phase_peaks(rows,load_s):
    L=[x for x in rows if x[0]<=load_s+5]; G=[x for x in rows if x[0]>load_s+5]
    pk=lambda R,i: max([x[i] for x in R],default=None)
    return {"load":{"bast_rss":pk(L,1),"bast_swap":pk(L,2),"xbox_ws":pk(L,3)},"gen":{"bast_rss":pk(G,1),"bast_swap":pk(G,2),"xbox_ws":pk(G,3)}}
R={}
for name,mode in [("q4fix-d3d12-ngl19-c4k","d3d12"),("q4fix-cpu-ngl19-c4k","cpu")]:
    S=Sampler()
    try: r=bench.bench_config(name,Q4,19,4096,mode)
    except Exception as e: r={"name":name,"error":"exc "+repr(e)}
    rows=S.done(); r["mem_timeline"]=rows
    if "load_s" in r: r["phase_peaks"]=phase_peaks(rows,r["load_s"])
    wl=bench.worker_log(); s=wl.rfind('[rpcworker] start')
    r["wlog"]=[l for l in wl[s:].splitlines() if l.strip() and 'connection' not in l and 'recv returned' not in l][-40:]
    R[name]=r
    print(name,json.dumps({k:r.get(k) for k in ("decode_tps_med","decode_tps_all","ttft_ms_med","peak_rss_mib","peak_swap_mib","peak_ws_mib","phase_peaks","last_token_line","error")}),flush=True)
    for l in r["wlog"][-12:]: print("  W|",l[:200],flush=True)
    json.dump(R,open(os.path.join(RES,"q4fix.json"),"w"),indent=2)
# correctness on the D3D12 config, then again after a worker restart
if "decode_tps_med" in R["q4fix-d3d12-ngl19-c4k"]:
    out={}
    for tag in ("run1","after_restart"):
        bench.worker_set_mode("d3d12"); bench.bast_start(Q4,19,4096,EP); ok,_=bench.bast_wait(300); print(tag,"server",ok,flush=True)
        out[tag]={}
        for nm,q,chk in correctness.CHECKS:
            a=correctness.ask(q); out[tag][nm]={"pass":bool(chk(a)),"ans":a}
            print(f"  [{tag}] {nm} pass={out[tag][nm]['pass']} :: {a[:100]!r}",flush=True)
        bench.worker_stop(); time.sleep(4)
    out["repeatable"]={k:out["run1"][k]["ans"]==out["after_restart"][k]["ans"] for k in out["run1"]}
    print("REPEATABLE:",out["repeatable"],flush=True)
    R["correctness_d3d12"]=out
    json.dump(R,open(os.path.join(RES,"q4fix.json"),"w"),indent=2)
print("=== Q4FIX DONE ===",flush=True)
