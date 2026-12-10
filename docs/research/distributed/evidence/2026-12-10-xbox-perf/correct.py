# correct.py <gguf> <tag>: fixed temp-0 prompts (determinism, reasoning, coding, tool call) through the Xbox worker
# (XCFG picks cpu_threadpool). Writes results/correct-<gguf>-<tag>.json; compare outputs across tags.
import sys,os,json,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import bench, rpcperf_lib as L
gguf,tag=sys.argv[1],sys.argv[2]
TOOL={"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}
CASES={"reason":"A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip? Answer with just the number.",
       "code":"Write a Python function is_prime(n). Only code.",
       "tool":"What's the weather in Leeds?"}
out={}
try:
    L.start(gguf,os.environ.get("MODE","d3d12"))
    for k,p in CASES.items():
        b={"messages":[{"role":"user","content":p}],"n_predict":96,"temperature":0,"seed":1,"cache_prompt":False}
        if k=="tool": b["tools"]=[TOOL]
        outs=[]
        for _ in range(2):
            m=L.req(b)["choices"][0]["message"]; outs.append(json.dumps({"c":m.get("content"),"r":m.get("reasoning_content"),"t":m.get("tool_calls")},sort_keys=True))
        out[k]={"same_twice":outs[0]==outs[1],"out":json.loads(outs[0])}; print(k,out[k]["same_twice"],outs[0][:160],flush=True)
finally:
    L.stop(); json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results",f"correct-{gguf}-{tag}.json"),"w"),indent=1)
