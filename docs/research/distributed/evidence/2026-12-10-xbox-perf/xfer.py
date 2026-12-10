# xfer.py: stream model files from stock xllama LocalState to the PC (for upload into the worker's LocalState).
import sys,os,ssl,http.client,base64,urllib.parse
sys.path.insert(0,r"C:\Users\matt\Projects\XboxAI-Bench\scripts"); import wdp
def get_stream(pfn,sub,name,dest):
    host,port,user,pw,thumb=wdp._profile()
    ctx=ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE
    c=http.client.HTTPSConnection(host,port,context=ctx,timeout=600)
    q=urllib.parse.urlencode({"knownfolderid":"LocalAppData","packagefullname":pfn,"path":"\LocalState\\"+sub,"filename":name})
    c.request("GET","/api/filesystem/apps/file?"+q,headers={"Authorization":"Basic "+base64.b64encode(f"{user}:{pw}".encode()).decode()})
    r=c.getresponse(); assert r.status==200,r.status; n=0
    with open(dest,"wb") as f:
        while (b:=r.read(8<<20)): f.write(b); n+=len(b)
    return n
if __name__=="__main__":
    sub,dst=sys.argv[1],sys.argv[2]; os.makedirs(dst,exist_ok=True)
    for name,size,_ in wdp.ls(sub):
        if name.endswith(".gguf"): print(name,get_stream(wdp.PFN_FULL,sub,name,os.path.join(dst,name)),size,flush=True)
