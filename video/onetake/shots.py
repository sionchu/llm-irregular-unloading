"""shots.json -> the list u1_playback.py reads: python shots.py <out folder> [subframes] [only this clip]. A changed shot replaces its old clip."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(os.path.dirname(HERE), "rec")


def spec(name, rec, out, shots):
    """Write rec\\shots_<name>.json and drop the clips that no longer match their shot."""
    os.makedirs(out, exist_ok=True)
    for s in shots:
        key, f = hashlib.md5(json.dumps({k: v for k, v in s.items() if k != "start"}).encode()).hexdigest(), os.path.join(out, s["name"])
        if os.path.exists(f + ".mp4") and not (os.path.exists(f + ".key") and open(f + ".key").read() == key):
            os.remove(f + ".mp4")
        open(f + ".key", "w").write(key)
    json.dump(dict(rec=rec, out=out, shots=shots), open(f"{REC}/shots_{name}.json", "w"))


if __name__ == "__main__":
    out, sub, only = (sys.argv[1:] + ["", "4", ""][len(sys.argv) - 1:])[:3]
    S = json.load(open(f"{HERE}/shots.json"))["shots"]
    for s in S:
        s["sub"] = min(s["sub"], int(sub))
    spec("onetake", f"{REC}/see300_cell.npz", out, [s for s in S if not only or s["name"] == only])
    print({s["name"]: len(s["rows"]) for s in S})
