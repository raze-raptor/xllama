# correctness on a Bastion-only model via run-bench2 (no RPC). args: tag model [extra]
import sys,os,json,time; sys.path.insert(0,'.')
os.environ["RB2"]="1"; os.environ.setdefault("BUILD","native")
import bench, correctness
tag,model=sys.argv[1],sys.argv[2]; os.environ["EXTRA"]=" ".join(sys.argv[3:])
bench.bast_start(model,99,4096,None); ok,ls=bench.bast_wait(400); print(tag,"server",ok,ls,flush=True)
if not ok: print(bench.sh("head -c 400 ~/bench-srv.log")[1]); sys.exit(1)
out={}
for nm,q,chk in correctness.CHECKS:
    a=correctness.ask(q,n=600); out[nm]={"pass":bool(chk(a)),"ans":a}
    print(f"  [{tag}] {nm} pass={out[nm]['pass']} :: ...{a.strip()[-110:]!r}",flush=True)
json.dump(out,open(os.path.join(bench.SP,"results",f"corr-{tag}.json"),"w"),indent=2)
bench.sh("pkill -9 -x llama-server; tmux kill-session -t bench")
