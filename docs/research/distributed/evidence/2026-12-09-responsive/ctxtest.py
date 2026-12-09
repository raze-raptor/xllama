# Needle recall at ~N prompt tokens + warm follow-up. usage: ctxtest.py <base_url> <tag> <approx_tokens>
import sys,json,time,urllib.request,os,random
BASE,TAG,N=sys.argv[1],sys.argv[2],int(sys.argv[3]); random.seed(7)
W="river stone market lantern orchard copper meadow harbor violet engine quiet summer ladder canvas signal".split()
paras=[" ".join(random.choice(W) for _ in range(60))+"." for _ in range(max(1,N//80))]
paras.insert(len(paras)//2,"Important note: the access code for the blue storage room is 7294.")
doc="\n\n".join(paras)
def ask(msgs):
    b={"messages":msgs,"max_tokens":64,"temperature":0,"cache_prompt":True,"chat_template_kwargs":{"enable_thinking":False}}
    t=time.time(); r=json.loads(urllib.request.urlopen(urllib.request.Request(BASE+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=3600).read())
    return r["choices"][0]["message"]["content"],round(time.time()-t,1),r["timings"]
m=[{"role":"user","content":doc+"\n\nWhat is the access code for the blue storage room? Reply with just the number."}]
a1,t1,tm1=ask(m)
m+=[{"role":"assistant","content":a1},{"role":"user","content":"Which room was that code for? Answer in three words or fewer."}]
a2,t2,tm2=ask(m)
r={"tag":TAG,"prompt_tokens":tm1["prompt_n"],"prefill_tps":round(tm1["prompt_per_second"],1),"turn1_s":t1,"recall_ok":"7294" in a1,"answer1":a1[:60],
   "followup_s":t2,"followup_cached":tm2.get("cache_n"),"followup_new":tm2["prompt_n"],"followup_ok":"blue" in a2.lower(),"answer2":a2[:60]}
print(json.dumps(r)); json.dump(r,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results",f"ctx-{TAG}.json"),"w"),indent=1)
