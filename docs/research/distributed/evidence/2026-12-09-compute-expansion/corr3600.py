import sys,json,time,os; sys.path.insert(0,'.')
import bench, correctness
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"; EP=f"{bench.XBOX}:50052"
out={}
for tag in ("run1","after_restart"):
    bench.worker_stop(); time.sleep(4)
    bench.worker_set_mode("d3d12"); bench.bast_start(Q4,int(os.environ.get("QNGL","19")),4096,os.environ.get("QEP",EP)); ok,_=bench.bast_wait(1200); print(tag,"server",ok,flush=True)
    out[tag]={}
    for nm,q,chk in correctness.CHECKS:
        if nm=="arithmetic": continue
        a=correctness.ask(q); out[tag][nm]={"pass":bool(chk(a)),"ans":a}
        print(f"  [{tag}] {nm} pass={out[tag][nm]['pass']} :: {a[:90]!r}",flush=True)
out["repeatable"]={k:out["run1"][k]["ans"]==out["after_restart"][k]["ans"] for k in out["run1"]}
base=json.load(open(os.path.join(bench.SP,"results","q4fix.json")))["correctness_d3d12"]["run1"]
out["same_as_3300_baseline"]={k:out["run1"][k]["ans"]==base[k]["ans"] for k in out["run1"]}
print("REPEATABLE",out["repeatable"],"SAME_AS_BASELINE",out["same_as_3300_baseline"],flush=True)
json.dump(out,open(os.path.join(bench.SP,"results","corr-" + os.environ.get("CTAG","3600") + ".json"),"w"),indent=2)
