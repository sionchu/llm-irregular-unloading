"""Collect logged LLM runs for viewer/index.html: python viewer/build.py <method> <out dir> [seeds...]
Reads data/results_irregular/<method>_<seed>[_trace].json and data/agent_img/<method>_<seed>/, writes index.html, wall_<seed>.json, img/."""
import json
import os
import shutil
import sys

from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
method, out = sys.argv[1], sys.argv[2]
seeds = sys.argv[3:] or ["300", "301", "302", "303", "304"]
os.makedirs(os.path.join(out, "img"), exist_ok=True)
shutil.copy(os.path.join(ROOT, "viewer", "index.html"), out)
walls = []
for s in seeds:
    base = os.path.join(ROOT, "data", "results_irregular", f"{method}_{s}")
    if not os.path.exists(base + "_trace.json"):
        continue
    trace, res = json.load(open(base + "_trace.json", encoding="utf-8")), json.load(open(base + ".json", encoding="utf-8"))
    after = {e["id"]: e.get("fell_after") or [] for e in res["log"] if e["result"] == "handoff"}  # dropped when a person took the item out
    turns, picked, fell, hand = [], 0, set(), 0
    for r in trace:
        img, d, o = r.get("image"), r.get("decision") or {}, r.get("outcome") or {}
        marks = {}
        if img:
            src = os.path.join(ROOT, "data", "agent_img", f"{method}_{s}", img)
            Image.open(src).save(os.path.join(out, "img", f"{s}_{img}"), quality=60)
            marks = {k: v["corners"] for k, v in json.load(open(src.replace(".jpg", ".json"))).items()}
        calls = []
        note = {}
        for c in r["calls"]:
            a = c.get("args") or {}
            if c["tool"] in ("execute_grasp", "hand_off") and c.get("ok"):
                note = dict(saw=a.get("image_note"), why=a.get("reason"))
            calls.append({k: v for k, v in dict(tool=c["tool"], item=a.get("item"), face=a.get("face"), ok=c.get("ok"), t=c.get("t"), result=c.get("result"),
                                                fall=c.get("would_fall"), hits=c.get("sweep_collisions"), failed=c.get("failed"), arm=c.get("arm_hits"),
                                                cover=c.get("pad_coverage"), error=c.get("error")).items() if v is not None})
        picked += o.get("result") == "picked"
        if d.get("action") == "handoff":
            o = dict(after=after.get(d["item"], []))
        fell |= set(o.get("fell") or []) | set(o.get("after") or [])
        hand += d.get("action") == "handoff"
        turns.append(dict(t=r["t"], img=f"img/{s}_{img}" if img else None, marks=marks, calls=calls, decision=d, outcome=o, latency=r.get("latency_s"),
                          picked=picked, fell=len(fell), hand=hand, **note))
    json.dump(turns, open(os.path.join(out, f"wall_{s}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    walls.append(dict(seed=int(s), n=res["n_boxes"], picked=res["picked"], fell=len(fell), hand=res["n_handoff"], turns=len(turns), model=res["model"]))
json.dump(walls, open(os.path.join(out, "walls.json"), "w"))
print(walls)
