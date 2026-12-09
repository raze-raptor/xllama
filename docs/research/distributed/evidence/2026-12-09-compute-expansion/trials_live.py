# 1 warmup + 3 warm 200-token trials against the already-loaded server on Bastion :8099
import sys,os,json,statistics; sys.path.insert(0,'.')
import bench
tag=sys.argv[1]; bench.upload_body()
runs=[bench.run_once(cap=900) for _ in range(4)]
for i,r in enumerate(runs): print(i,{k:r.get(k) for k in ("decode_tps","ttft_ms","predicted_n","peak_rss_mib","peak_swap_mib","peak_ws_mib","error")},flush=True)
w=runs[1:]; res={"tag":tag,"decode_tps_all":[r.get("decode_tps") for r in w],"decode_tps_med":statistics.median([r["decode_tps"] for r in w]),"ttft_ms_med":statistics.median([r["ttft_ms"] for r in w]),"runs":runs,
 "srv_alloc":bench.sh("grep -iE 'buffer size|offloaded|CPU_Mapped|RPC' ~/bench-srv.log | head -30",timeout=30)[1].splitlines()}
json.dump(res,open(os.path.join(bench.SP,"results",f"live-{tag}.json"),"w"),indent=2)
print("MED",res["decode_tps_med"],res["ttft_ms_med"])
