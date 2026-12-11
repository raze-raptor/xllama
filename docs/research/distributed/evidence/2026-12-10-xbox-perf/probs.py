# probs.py <gguf> <cpu|d3d12>: 64 greedy tokens with top-5 probs per step (llama-server /completion n_probs).
import sys,os,json;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import rpcperf_lib as L,bench,subprocess
g,mode=sys.argv[1],sys.argv[2]
def comp(b):
    r=subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}","curl -s -m 900 http://127.0.0.1:8099/completion -H 'Content-Type: application/json' --data-binary @-"],input=json.dumps(b),capture_output=True,text=True,encoding="utf-8",timeout=960); return json.loads(r.stdout)
try:
    L.start(g,mode); d=comp({"prompt":"The three most important ideas in computer science are","n_predict":64,"temperature":0,"n_probs":5,"cache_prompt":False})
    json.dump(d["completion_probabilities"],open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results",f"probs-{g}-{mode}.json"),"w"))
finally: L.stop()
