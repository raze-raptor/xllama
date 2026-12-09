# Repeatable quality + latency set against an OpenAI-compatible endpoint. usage: evalset.py <base_url> <tag> [think|nothink] [model]
import sys,json,time,re,subprocess,urllib.request,os,statistics
BASE,TAG=sys.argv[1].rstrip("/"),sys.argv[2]; MODE=sys.argv[3] if len(sys.argv)>3 else "think"; MODEL=sys.argv[4] if len(sys.argv)>4 else "auto"
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"results",f"eval-{TAG}-{MODE}.json")
def chat(messages,tools=None,n=2048,think=None):
    think=MODE=="think" if think is None else think
    b={"model":MODEL,"messages":messages,"max_tokens":n,"temperature":0,"seed":1,"stream":True,"cache_prompt":True,
       "chat_template_kwargs":{"enable_thinking":think}}
    if tools: b["tools"]=tools
    t0=time.time(); r=urllib.request.urlopen(urllib.request.Request(BASE+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=1800)
    first=first_ans=None; content=""; reason=""; nr=0; calls={}; tim=None
    for line in r:
        line=line.decode().strip()
        if not line.startswith("data:") or line=="data: [DONE]": continue
        j=json.loads(line[5:]); tim=j.get("timings",tim)
        for c in j.get("choices",[]):
            d=c.get("delta",{})
            if d.get("reasoning_content"): reason+=d["reasoning_content"]; nr+=1; first=first or time.time()
            if d.get("content"): content+=d["content"]; first=first or time.time(); first_ans=first_ans or time.time()
            for tc in d.get("tool_calls") or []:
                first=first or time.time(); first_ans=first_ans or time.time()
                e=calls.setdefault(tc.get("index",0),{"name":"","arguments":""}); f=tc.get("function",{})
                e["name"]+=f.get("name") or ""; e["arguments"]+=f.get("arguments") or ""
    end=time.time(); f=lambda t: round((t-t0)*1000) if t else None
    return {"content":content,"reasoning_chunks":nr,"tool_calls":list(calls.values()),"ttft_stream_ms":f(first),"t_first_answer_ms":f(first_ans),"total_ms":f(end),
            "prompt_n":(tim or {}).get("prompt_n"),"cache_n":(tim or {}).get("cache_n"),"predicted_n":(tim or {}).get("predicted_n"),
            "decode_tps":(tim or {}).get("predicted_per_second"),"prefill_tps":(tim or {}).get("prompt_per_second")}
def ans(r): return re.sub(r"<think>.*?</think>","",r["content"],flags=re.S).strip()
def code_ok(r):
    m=re.findall(r"```(?:python)?\n(.*?)```",r["content"],re.S)
    if not m: return False
    test=m[-1]+"\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]\nprint('OK')"
    try: return subprocess.run([sys.executable,"-I","-c",test],capture_output=True,text=True,timeout=20).stdout.strip()=="OK"
    except Exception: return False
TOOLS=[{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"]}}},
       {"type":"function","function":{"name":"add","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}},
       {"type":"function","function":{"name":"create_event","description":"Create a calendar event (mock)","parameters":{"type":"object","properties":{"title":{"type":"string"},"date":{"type":"string","description":"YYYY-MM-DD"},"time":{"type":"string","description":"HH:MM 24h"}},"required":["title","date"]}}}]
def tc(r,name,chk):
    if not r["tool_calls"]: return False
    c=r["tool_calls"][0]
    try: a=json.loads(c["arguments"] or "{}")
    except Exception: return False
    return c["name"]==name and chk(a)
CASES=[
 ("fact","What is the capital of Australia? Answer in one word.",None,lambda r:"canberra" in ans(r).lower()),
 ("fact","What is the chemical symbol for gold?",None,lambda r:re.search(r"\bAu\b",ans(r)) is not None),
 ("code","Write a Python function merge_intervals(intervals) that merges overlapping intervals given as lists [start, end] and returns them sorted. Reply with only the code in one ```python block.",None,code_ok),
 ("reason","A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents? End with 'Answer: <number>'.",None,lambda r:re.search(r"Answer:\s*\**5\b",ans(r)) is not None),
 ("reason","Alice is older than Bob. Bob is older than Carol. Dave is younger than Carol. Who is the second youngest? End with 'Answer: <name>'.",None,lambda r:re.search(r"Answer:\s*\**Carol",ans(r)) is not None),
 ("reason","If 3 machines make 3 widgets in 3 minutes, how many minutes do 100 machines need to make 100 widgets? End with 'Answer: <number>'.",None,lambda r:re.search(r"Answer:\s*\**3\b",ans(r)) is not None),
 ("instr","List exactly three fruits, one per line, all lowercase, no numbering, no other text.",None,lambda r:[l.strip() for l in ans(r).splitlines() if l.strip()]==[l.strip().lower() for l in ans(r).splitlines() if l.strip()] and len([l for l in ans(r).splitlines() if l.strip()])==3 and not re.search(r"[0-9.\-*]",ans(r))),
 ("instr",'Return a JSON object with keys "name" (string) and "year" (integer) for the first person to walk on the Moon. Output only the JSON.',None,lambda r:(lambda j:j and "armstrong" in str(j.get("name","")).lower() and j.get("year")==1969)((lambda s:json.loads(s) if s else None)(re.sub(r"^```(json)?|```$","",ans(r).strip(),flags=re.M).strip() or None))),
 ("tool","What's the weather in Leeds in celsius?",TOOLS,lambda r:tc(r,"get_weather",lambda a:"leeds" in str(a.get("city","")).lower() and a.get("unit") in (None,"c"))),
 ("tool","Use the tool to add 1234 and 4321.",TOOLS,lambda r:tc(r,"add",lambda a:{int(a.get("a",0)),int(a.get("b",0))}=={1234,4321})),
 ("tool","Book a dentist appointment on 2027-01-15 at 14:30.",TOOLS,lambda r:tc(r,"create_event",lambda a:a.get("date")=="2027-01-15" and str(a.get("time","")).startswith("14:30"))),
 ("tool","Is it raining in Paris right now?",TOOLS,lambda r:tc(r,"get_weather",lambda a:"paris" in str(a.get("city","")).lower())),
 ("tool","Say hello in French. Do not use any tools.",TOOLS,lambda r:not r["tool_calls"] and "bonjour" in ans(r).lower()),
]
def main():
    res=[]
    for cat,q,tools,chk in CASES:
        try: r=chat([{"role":"user","content":q}],tools); r["ok"]=bool(chk(r))
        except Exception as e: r={"ok":False,"err":repr(e)[:200]}
        r.update(cat=cat,q=q); res.append(r); print(cat,r.get("ok"),r.get("ttft_stream_ms"),r.get("t_first_answer_ms"),r.get("total_ms"),r.get("reasoning_chunks"),flush=True)
    # follow-up: same conversation twice, second turn reuses the cached prefix
    conv=[{"role":"user","content":"Explain in two sentences what a hash map is."}]
    a=chat(conv,n=1024); conv+= [{"role":"assistant","content":ans(a)},{"role":"user","content":"Now give one downside in one sentence."}]
    b=chat(conv,n=1024); res.append({"cat":"followup","turn1":{k:a[k] for k in a if k!="content"},"turn2":{k:b[k] for k in b if k!="content"},"turn2_answer":ans(b)[:300]})
    print("followup t1",a["ttft_stream_ms"],a["total_ms"],"t2",b["ttft_stream_ms"],b["total_ms"],"cache_n",b["cache_n"],"prompt_n",b["prompt_n"],flush=True)
    sc={c:f"{sum(r['ok'] for r in res if r.get('cat')==c)}/{sum(1 for r in res if r.get('cat')==c)}" for c in ("fact","code","reason","instr","tool")}
    tot=sum(r.get("ok",False) for r in res if "ok" in r)
    summ={"tag":TAG,"mode":MODE,"score":f"{tot}/{len(CASES)}","by_cat":sc,"median_total_ms":statistics.median([r["total_ms"] for r in res if r.get("total_ms")]),
          "median_ttft_ms":statistics.median([r["ttft_stream_ms"] for r in res if r.get("ttft_stream_ms")]),"median_first_answer_ms":statistics.median([r["t_first_answer_ms"] for r in res if r.get("t_first_answer_ms")])}
    print("SUMMARY",json.dumps(summ),flush=True); json.dump({"summary":summ,"results":res},open(OUT,"w"),indent=1)
main()
