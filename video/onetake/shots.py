"""shots.json -> the list u1_playback.py reads: python shots.py <out folder> [subframes] [only this clip]. A changed shot replaces its old clip."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(os.path.dirname(HERE), "rec")
out, sub, only = (sys.argv[1:] + ["", "4", ""][len(sys.argv) - 1:])[:3]
d = json.load(open(f"{HERE}/shots.json"))
os.makedirs(out, exist_ok=True)
for s in d["shots"]:
    s["sub"] = min(s["sub"], int(sub))
    key, f = hashlib.md5(json.dumps(s).encode()).hexdigest(), os.path.join(out, s["name"])
    if os.path.exists(f + ".mp4") and not (os.path.exists(f + ".key") and open(f + ".key").read() == key):
        os.remove(f + ".mp4")
    open(f + ".key", "w").write(key)
json.dump(dict(rec=f"{REC}/see300_cell.npz", out=out, shots=[s for s in d["shots"] if not only or s["name"] == only]), open(f"{REC}/shots_onetake.json", "w"))
print({s["name"]: len(s["rows"]) for s in d["shots"]})
