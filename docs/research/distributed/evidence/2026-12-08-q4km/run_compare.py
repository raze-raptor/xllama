import sys,time,json,os
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench, correctness
bench.repin()
Q4="/home/matt/xboxai-rpc/models/qwen3-14b-q4km.gguf"
Q3="/home/matt/xboxai-rpc/models/qwen3-14b-q3ks.gguf"
RES=r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad\results"
CODE="Write a Python function is_palindrome(s) that ignores case, spaces and punctuation. Return only the code."
REASON="A bat and ball cost 1.10 pounds together. The bat costs 1.00 pound more than the ball. How much does the ball cost? Think step by step."
def answers(tag):
    c=correctness.ask(CODE); r=correctness.ask(REASON)
    print(f"\n######## {tag} ########\n[CODE]\n{c[:500]}\n[REASON]\n{r[:500]}",flush=True)
    return {"code":c,"reason":r}
out={}
# Q4 winner
bench.worker_set_mode("cpu"); bench.bast_start(Q4,19,4096,f"{bench.XBOX}:50052")
ok,_=bench.bast_wait(260); print("Q4 ngl19 c4096 server:",ok,flush=True)
out["q4_r1"]=answers("Q4_K_M ngl19 c4096 (run1)")
# restart worker, recheck Q4
print("--- restart worker ---",flush=True)
bench.worker_stop(); time.sleep(4); bench.worker_set_mode("cpu")
bench.bast_start(Q4,19,4096,f"{bench.XBOX}:50052"); ok,_=bench.bast_wait(260); print("Q4 after restart:",ok,flush=True)
out["q4_r2"]=answers("Q4_K_M ngl19 c4096 (after restart)")
out["q4_repeatable"]= out["q4_r1"]["code"]==out["q4_r2"]["code"] and out["q4_r1"]["reason"]==out["q4_r2"]["reason"]
print("Q4 REPEATABLE:",out["q4_repeatable"],flush=True)
# Q3 same prompts
bench.worker_set_mode("cpu"); bench.bast_start(Q3,20,4096,f"{bench.XBOX}:50052")
ok,_=bench.bast_wait(260); print("Q3 ngl20 c4096 server:",ok,flush=True)
out["q3"]=answers("Q3_K_S ngl20 c4096")
json.dump(out,open(os.path.join(RES,"compare.json"),"w"),indent=2)
print("\n=== COMPARE DONE ===",flush=True)
