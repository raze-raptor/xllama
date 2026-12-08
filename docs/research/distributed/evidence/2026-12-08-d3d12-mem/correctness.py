import sys; sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench, json, subprocess
# Usage: correctness.py  (assumes server already serving the winning config on :8099)
CHECKS=[
 ("arithmetic","What is 17 * 23? Answer with the number only.", lambda s: "391" in s),
 ("coding","Write a Python one-liner that reverses a string s. Output only the code.", lambda s: "[::-1]" in s.replace(" ","")),
 ("reasoning","A train leaves at 14:35 and arrives at 17:10. How long is the journey? Give hours and minutes.", lambda s: ("2" in s and "35" in s)),
]
def ask(q,n=220):
    body=json.dumps({"messages":[{"role":"user","content":q}],"n_predict":n,"temperature":0,"seed":1,"cache_prompt":False})
    subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}","cat > ~/ck-req.json"],input=body,text=True,timeout=30)
    bench.sh("rm -f ~/ck-resp.json ~/ck-done; tmux kill-session -t ck 2>/dev/null")
    subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}",
      "tmux new-session -d -s ck 'curl -s http://127.0.0.1:8099/v1/chat/completions -H \"Content-Type: application/json\" --data-binary @$HOME/ck-req.json -o $HOME/ck-resp.json; touch $HOME/ck-done'"],timeout=30)
    import time; t=time.time()
    while time.time()-t<300:
        rc,o,_=bench.sh("test -f ~/ck-done && echo done"); 
        if o=="done": break
        time.sleep(2)
    rc,js,_=bench.sh("cat ~/ck-resp.json",timeout=20)
    d=json.loads(js); m=d["choices"][0]["message"]
    return (m.get("content") or "")+" "+(m.get("reasoning_content") or "")
if __name__=="__main__":
    label=sys.argv[1] if len(sys.argv)>1 else "winner"
    out={}
    for name,q,chk in CHECKS:
        a=ask(q); ok=chk(a); out[name]={"ok":ok,"ans":a[:200]}
        print(f"[{name}] pass={ok} :: {a[:120]!r}",flush=True)
    json.dump(out,open(rf"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad\results\correctness-{label}.json","w"),indent=2)
    print("ALL PASS:",all(v["ok"] for v in out.values()),flush=True)
