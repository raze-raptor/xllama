"""Install an MSIX (+ dependency appx + cert) via WDP packagemanager, then poll state.
  python scripts/wdp_install.py <main.msix> [dep.appx ...]"""
import json, os, sys, time, uuid, urllib.parse
sys.path.insert(0, os.path.dirname(__file__)); import wdp
main, deps = sys.argv[1], sys.argv[2:]
bnd = uuid.uuid4().hex
parts = b""
for p in [main] + deps + [os.path.splitext(main)[0] + ".cer"]:
    if not os.path.exists(p): continue
    n = os.path.basename(p)
    parts += f"--{bnd}\r\nContent-Disposition: form-data; name=\"{n}\"; filename=\"{n}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode() + open(p, "rb").read() + b"\r\n"
parts += f"--{bnd}--\r\n".encode()
st, txt = wdp.request("POST", "api/app/packagemanager/package?" + urllib.parse.urlencode({"package": os.path.basename(main)}),
                      parts, {"Content-Type": f"multipart/form-data; boundary={bnd}"}, timeout=600)[:2]
print("upload", st, txt[:300] if isinstance(txt, str) else txt[:300])
for _ in range(120):
    st, txt = wdp.request("GET", "api/app/packagemanager/state")[:2]
    if st != 204:
        print("state", st, txt if isinstance(txt, str) else txt.decode("utf-8", "replace")); break
    time.sleep(2)
