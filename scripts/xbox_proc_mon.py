"""Sample a console process's memory/CPU via WDP once per second.  python scripts/xbox_proc_mon.py <image.exe> <seconds> <out>"""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(__file__)); import wdp
img, secs, out = sys.argv[1].lower(), float(sys.argv[2]), sys.argv[3]
t0 = time.time()
with open(out, "w") as f:
    while time.time() - t0 < secs:
        try:
            for p in json.loads(wdp.request("GET", "api/resourcemanager/processes")[1])["Processes"]:
                if p.get("ImageName", "").lower() == img:
                    f.write(f"{time.time()-t0:.1f} private_mb={p['PrivateWorkingSet']>>20} ws_mb={p['WorkingSetSize']>>20} commit_mb={p.get('TotalCommit',0)>>20} cpu={p.get('CPUUsage',0):.1f}\n"); f.flush()
        except Exception as e:
            f.write(f"err {e}\n")
        time.sleep(1)
