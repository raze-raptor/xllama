import sys,json,time; sys.path.insert(0,'.')
import bench
bench.repin()
M=sys.argv[1] if len(sys.argv)>1 else "/home/matt/xboxai-rpc/models/spark-x26-4b-q4km.gguf"
ngl=int(sys.argv[2]) if len(sys.argv)>2 else 10; ctx=int(sys.argv[3]) if len(sys.argv)>3 else 4096
bench.worker_set_mode("d3d12"); bench.bast_start(M,ngl,ctx,f"{bench.XBOX}:50052"); ok,_=bench.bast_wait(300); print("server",ok,flush=True)
rc,out,_=bench.sh("""curl -s -m 200 http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"n_predict":40,"temperature":0}' | head -c 400""",timeout=230)
print("resp:",out,flush=True)
bench.worker_stop(); time.sleep(3)
log=bench.worker_log(); s=log.rfind('[rpcworker] start')
for l in [x for x in log[s:].splitlines() if x.strip() and 'connection' not in x and 'recv returned' not in x][-22:]: print("W|",l[:220])
