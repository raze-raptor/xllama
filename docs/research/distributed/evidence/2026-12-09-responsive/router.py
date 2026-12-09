#!/usr/bin/env python3
"""OpenAI-compatible front door on Bastion (127.0.0.1:8090). Routes to backends that are already loaded; never loads models.
Backends: cluster = llama-server started by ~/cluster.sh (127.0.0.1:8099; profile read from its model path),
          pc = PC-local llama-server reached through the PC's reverse tunnel (127.0.0.1:50071).
model: "auto" (default) | "quick" | "hard" | a profile name (big, q14, fast, pc) for an explicit override."""
import http.server,http.client,json,sys,time,socketserver,os
BAD={}  # backend name -> time it streamed an error; skipped for 300 s
CLUSTER=("127.0.0.1",8099); PC=("127.0.0.1",50071)
PROFILE_OF={"qwen36-35b":"big","qwen3-14b":"q14","bonsai":"fast"}
def get(addr,path,t=2):
    try:
        c=http.client.HTTPConnection(*addr,timeout=t); c.request("GET",path); r=c.getresponse(); b=r.read(); return r.status,b
    except Exception: return None,b""
def backends():
    """{name: addr} of healthy backends. cluster is named by the profile it is serving."""
    up={}
    s,_=get(CLUSTER,"/health")
    if s==200 and not worker_lost() and cluster_state()!="down":
        _,p=get(CLUSTER,"/props"); m=json.loads(p or b"{}").get("model_path","")
        up[next((v for k,v in PROFILE_OF.items() if k in m),"cluster")]=CLUSTER
    if get(PC,"/health")[0]==200: up["pc"]=PC
    return up
def cluster_state(f=os.path.expanduser("~/cluster-state")):
    """cluster.sh auto writes "down" as soon as a profile's worker stops answering (checked every ~2 s)."""
    try: return open(f).read().strip()
    except OSError: return ""
def worker_lost(log=os.path.expanduser("~/cluster-srv.log")):
    """llama.cpp keeps /health ok after an RPC worker is lost; cluster.sh rewrites this log per launch, so the marker means the live server is dead."""
    try: return "an RPC worker was lost" in open(log,errors="replace").read()[-200000:]
    except OSError: return False
HARD_WORDS=("step by step","prove","debug","refactor","analy","design","explain why","write a","implement")
def is_hard(body):
    text=" ".join(str(m.get("content","")) for m in body.get("messages",[]))
    return bool(body.get("tools")) or len(text)>1500 or any(w in text.lower() for w in HARD_WORDS)
def route(model,hard,up):
    """Ordered candidate list. Quick: fastest first. Hard: most capable first. Explicit name: only that."""
    if model in ("big","q14","fast","pc","cluster"): return [model] if model in up and time.time()-BAD.get(model,0)>300 else []
    order=["big","pc","q14","fast","cluster"] if (model=="hard" or (model=="auto" and hard)) else ["pc","fast","q14","big","cluster"]
    return [b for b in order if b in up and time.time()-BAD.get(b,0)>300]
class H(http.server.BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def reply(self,code,obj):
        b=json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        up=backends()
        if self.path.startswith("/v1/models"): return self.reply(200,{"object":"list","data":[{"id":n,"object":"model"} for n in ["auto","quick","hard",*up]]})
        return self.reply(200 if up else 503,{"status":"ok" if up else "no backend","backends":list(up)})
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers.get("Content-Length",0))) or b"{}")
        model=body.get("model","auto"); hard=is_hard(body); up=backends()
        body.setdefault("chat_template_kwargs",{}).setdefault("enable_thinking",False)  # thinking: same score, ~4x slower (measured)
        for name in route(model,hard,up):
            try:
                c=http.client.HTTPConnection(*up[name],timeout=1800); c.request("POST",self.path,json.dumps(body).encode(),{"Content-Type":"application/json"}); r=c.getresponse()
                if r.status>=500: r.read(); continue   # e.g. lost RPC worker: try the next backend
                head=b""   # llama.cpp reports a dead RPC node as HTTP 200 + in-band error: hold back until the first data line
                while b"data:" not in head and b"{" not in head:
                    chunk=r.read1(65536)
                    if not chunk: break
                    head+=chunk
                if b'"error"' in head.split(b"choices")[0] and b'"choices"' not in head: BAD[name]=time.time(); continue
                self.send_response(r.status); self.send_header("Content-Type",r.getheader("Content-Type","application/json")); self.send_header("X-Routed-To",name); self.send_header("Transfer-Encoding","chunked"); self.end_headers()
                self.wfile.write(b"%x\r\n%s\r\n"%(len(head),head))
                try:
                    while (chunk:=r.read1(65536)): self.wfile.write(b"%x\r\n%s\r\n"%(len(chunk),chunk)); self.wfile.flush()
                except (ConnectionError,OSError,http.client.HTTPException):  # backend killed mid-answer (worker dropped)
                    BAD[name]=time.time(); e=b'data: {"error":{"code":503,"message":"backend lost mid-answer; retry"}}\n\n'
                    self.wfile.write(b"%x\r\n%s\r\n"%(len(e),e))
                self.wfile.write(b"0\r\n\r\n"); sys.stderr.write(f"{time.strftime('%T')} {model} hard={hard} -> {name}\n"); return
            except (ConnectionError,OSError,http.client.HTTPException): continue
        self.reply(503,{"error":{"message":f"no healthy backend for model={model}; up={list(up)}. Start one with ~/cluster.sh <profile>."}})
class S(socketserver.ThreadingMixIn,http.server.HTTPServer): daemon_threads=True
def selftest():
    up={"big":1,"pc":1,"fast":1}
    assert route("auto",False,up)==["pc","fast","big"] and route("auto",True,up)==["big","pc","fast"]
    assert route("q14",False,up)==[] and route("big",False,up)==["big"] and route("auto",True,{"q14":1})==["q14"]
    import tempfile; f=tempfile.NamedTemporaryFile("w",delete=False); f.write("x an RPC worker was lost; reload"); f.close()
    assert worker_lost(f.name) and not worker_lost(f.name+"-missing"); os.unlink(f.name)
    BAD["pc"]=time.time(); assert route("auto",False,up)==["fast","big"]; BAD.clear()
    assert is_hard({"tools":[1],"messages":[]}) and not is_hard({"messages":[{"content":"hi"}]})
if __name__=="__main__":
    selftest()
    if sys.argv[1:]!=["--test"]: S(("127.0.0.1",8090),H).serve_forever()
