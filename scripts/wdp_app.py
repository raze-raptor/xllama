"""Launch / terminate an app via WDP taskmanager.  python scripts/wdp_app.py launch|stop <PackageFullName> <AUMID>"""
import base64, sys, os
sys.path.insert(0, os.path.dirname(__file__)); import wdp
b = lambda s: base64.b64encode(s.encode()).decode()
op, pfn, aumid = sys.argv[1], sys.argv[2], sys.argv[3]
if op == "launch":
    print(wdp.request("POST", f"api/taskmanager/app?appid={b(aumid)}&package={b(pfn)}")[:2])
else:
    print(wdp.request("DELETE", f"api/taskmanager/app?package={b(pfn)}")[:2])
