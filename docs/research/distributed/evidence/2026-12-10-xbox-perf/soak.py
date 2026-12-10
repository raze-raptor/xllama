# soak.py <gguf> <n>: n back-to-back 700-token-prompt/128-token requests through the worker; worker WS after each; then the worker's profile lines.
import sys,os,json,time;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import bench,perfx,rpcperf_lib as L
g,n=sys.argv[1],int(sys.argv[2]); rec=[]
try:
    L.start(g,"d3d12")
    for i in range(n):
        d=L.req({"messages":[{"role":"user","content":f"Soak {i} ({time.time_ns()%997}).\n"+perfx.PROMPT}],"n_predict":128,"temperature":0,"ignore_eos":True,"cache_prompt":False})
        rec.append({"i":i,"decode_tps":round(d["timings"]["predicted_per_second"],2),"ws_mib":round(bench.worker_mem_mb())}); print(rec[-1],flush=True)
finally:
    L.stop(); bench.worker_stop(); time.sleep(3)
    prof=[l for l in bench.worker_log().splitlines() if "prof graphs" in l or "token=" in l][-4:]
    print("\n".join(prof))
    json.dump({"gguf":g,"runs":rec,"prof":prof},open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results",f"soak-{g}.json"),"w"),indent=1)
