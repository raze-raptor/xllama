import sys,json,time,os; sys.path.insert(0,'.')
import bench, correctness
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"; EP=f"{bench.XBOX}:50052"
q="What is 17 * 23? Answer with the number only."
out={}
for tag,mode in [("d3d12_run1","d3d12"),("d3d12_after_restart","d3d12"),("cpu","cpu")]:
    bench.worker_stop(); time.sleep(4)
    bench.worker_set_mode(mode); bench.bast_start(Q4,19,4096,EP); ok,_=bench.bast_wait(300)
    a=correctness.ask(q,n=800)
    out[tag]={"pass":"391" in a,"ans":a}
    tail=a.strip()[-160:].replace("\n"," ")
    print(f"[{tag}] server={ok} pass={'391' in a} len={len(a)} :: ...{tail!r}",flush=True)
out["d3d12_repeatable"]=out["d3d12_run1"]["ans"]==out["d3d12_after_restart"]["ans"]
out["d3d12_equals_cpu"]=out["d3d12_run1"]["ans"]==out["cpu"]["ans"]
print("d3d12 repeatable:",out["d3d12_repeatable"],"| d3d12 == cpu text:",out["d3d12_equals_cpu"],flush=True)
json.dump(out,open(os.path.join(bench.SP,"results","arith_long.json"),"w"),indent=2)
