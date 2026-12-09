# PC-local Vulkan llama-server: speed (3 warm 200-token runs), correctness, and a minimal tool-call test.
import subprocess,sys,json,time,urllib.request,statistics,os
BIN=r"C:\Users\matt\Projects\tools\llama-vulkan-build\bin\llama-server.exe"
sys.path.insert(0,os.path.dirname(__file__)); import bench, correctness
def post(body,t=600):
    r=urllib.request.Request("http://127.0.0.1:8098/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r,timeout=t).read())
TOOLS=[{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"]}}},
       {"type":"function","function":{"name":"add","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}}]
TCASES=[("What's the weather in Leeds in celsius?","get_weather",lambda a:"leeds" in str(a.get("city","")).lower()),
        ("Use the tool to add 1234 and 4321.","add",lambda a:{int(a.get("a",0)),int(a.get("b",0))}=={1234,4321}),
        ("Is it raining in Paris right now?","get_weather",lambda a:"paris" in str(a.get("city","")).lower())]
def run(tag,model,ngl):
    log=open(os.path.join(bench.SP,"results",f"pc-{tag}-srv.log"),"w")
    p=subprocess.Popen([BIN,"-m",model,"-ngl",str(ngl),"-c","4096","--host","127.0.0.1","--port","8098","--no-warmup","--jinja"],stdout=log,stderr=subprocess.STDOUT)
    t0=time.time()
    while True:
        try: urllib.request.urlopen("http://127.0.0.1:8098/health",timeout=3); break
        except Exception: time.sleep(3)
        if time.time()-t0>600 or p.poll() is not None: p.kill(); return {"tag":tag,"error":"load failed"}
    load=time.time()-t0; res={"tag":tag,"model":os.path.basename(model),"ngl":ngl,"load_s":round(load,1)}
    body={"messages":[{"role":"user","content":bench.PROMPT}],"n_predict":200,"temperature":0,"seed":1,"ignore_eos":True,"cache_prompt":False}
    runs=[post(body)["timings"] for _ in range(4)][1:]
    res["decode_tps_all"]=[round(t["predicted_per_second"],2) for t in runs]; res["decode_tps_med"]=statistics.median(res["decode_tps_all"]); res["ttft_ms_med"]=statistics.median([t["prompt_ms"] for t in runs])
    res["checks"]={}
    for nm,q,chk in correctness.CHECKS:
        m=post({"messages":[{"role":"user","content":q}],"n_predict":1500,"temperature":0,"seed":1})["choices"][0]["message"]
        a=(m.get("content") or "")+" "+(m.get("reasoning_content") or ""); res["checks"][nm]=bool(chk(a))
    ok=0; res["tools"]=[]
    for q,fn,chk in TCASES:
        try:
            m=post({"messages":[{"role":"user","content":q}],"tools":TOOLS,"n_predict":1500,"temperature":0})["choices"][0]["message"]
            tc=(m.get("tool_calls") or [{}])[0].get("function",{}); args=json.loads(tc.get("arguments") or "{}")
            good=tc.get("name")==fn and chk(args)
        except Exception as e: good=False; tc={"err":repr(e)[:80]}
        ok+=good; res["tools"].append({"q":q,"call":tc,"ok":good})
    res["tool_score"]=f"{ok}/{len(TCASES)}"
    p.kill(); p.wait(); log.close()
    print(json.dumps({k:v for k,v in res.items() if k!="tools"}),flush=True); return res
if __name__=="__main__":
    M=r"C:\Users\matt\.lmstudio\models"
    out=[run("qwen35-9b-q4km",M+r"\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf",99),
         run("q14-q3ks",M+r"\bartowski\Qwen_Qwen3-14B-GGUF\Qwen_Qwen3-14B-Q3_K_S.gguf",99),
         run("mimo-9b-q8",r"C:\Users\matt\Projects\XboxAI-Models\src\mimo-q8.gguf",28)]
    json.dump(out,open(os.path.join(bench.SP,"results","pclocal.json"),"w"),indent=2)
