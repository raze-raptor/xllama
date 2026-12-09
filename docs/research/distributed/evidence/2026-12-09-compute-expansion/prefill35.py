import sys,os,json,time,subprocess; sys.path.insert(0,'.')
os.environ.update(RB2="1",BUILD="native",EXTRA="-ts 11,21")
import bench
bench.worker_set_mode("d3d12")
bench.bast_start("/home/matt/xboxai-rpc/models/qwen36-35b-a3b-iq3xxs.gguf",32,4096,"192.168.0.141:50052,127.0.0.1:50070")
ok,ls=bench.bast_wait(1200); print("server",ok,ls,flush=True)
arch=bench.sh("grep -E 'print_info: (n_layer|n_head_kv|n_embd_head_k|full_attention|n_ctx_train|expert_count|expert_used)|KV buffer|llama_kv_cache' ~/bench-srv.log | head -20",timeout=30)[1]; print(arch,flush=True)
text=" ".join(f"Line {i}: the inventory record shows item {i*7%113} stored in bay {i%17}." for i in range(170))
body=json.dumps({"messages":[{"role":"user","content":text+"\nWhich bay holds item 42? Answer briefly."}],"n_predict":64,"temperature":0,"cache_prompt":False})
subprocess.run(["ssh","-i",bench.KEY,f"matt@{bench.BAST}","cat > ~/p35.json"],input=body.encode(),timeout=30)
for i in range(2):
    rc,js,_=bench.sh("curl -s -m 900 http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' --data-binary @$HOME/p35.json",timeout=960)
    t=json.loads(js)["timings"]; print("prompt_n",t["prompt_n"],"prefill tok/s",round(t["prompt_per_second"],1),"decode tok/s",round(t["predicted_per_second"],2),flush=True)
json.dump({"arch":arch,"timings":t},open(os.path.join(bench.SP,"results","prefill35.json"),"w"),indent=2)
