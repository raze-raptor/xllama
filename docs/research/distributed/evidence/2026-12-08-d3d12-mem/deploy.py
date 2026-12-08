import sys,os,time,json,uuid
sys.path.insert(0, r"C:\Users\matt\AppData\Local\Temp\claude\s\130890407278\scratchpad")
import bench
bench.repin()
msix=sys.argv[1]; name=os.path.basename(msix)
b=uuid.uuid4().hex
body=(f"--{b}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()+open(msix,'rb').read()+f"\r\n--{b}--\r\n".encode()
s,r=bench.req('POST','api/app/packagemanager/package?package='+name,body=body,headers={'Content-Type':'multipart/form-data; boundary='+b},timeout=300)
print("install POST:",s,r[:200] if r else r,flush=True)
for i in range(60):
    time.sleep(3)
    try: s,r=bench.req('GET','api/app/packagemanager/state',timeout=30)
    except Exception as e: print("state err",e); continue
    print("state:",s,(r or b'')[:200],flush=True)
    if s==200: break
s,b2=bench.req('GET','api/app/packagemanager/packages');pk=json.loads(b2)['InstalledPackages']
print([p['PackageFullName'] for p in pk if 'RpcWorker' in p['PackageFullName'] or 'xllama' in p['PackageFullName']])
