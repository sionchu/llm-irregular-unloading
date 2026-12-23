"""Shots of the physical-arm video. `python arm_shots.py spec` writes rec/shots_<run>.json for sim/u1_playback.py;
`python arm_shots.py data` copies the rendered clips to public/arm and writes src/arm/arm.json."""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
REC, OUT = os.path.join(HERE, "rec"), os.path.join(HERE, "clips", "arm")
WIDE = [[1.75, -4.3, 2.7], [-0.25, -0.2, 1.1], 15]
NEAR = [[1.9, -3.6, 2.4], [-0.1, -0.1, 1.05], 14]
TL_FRAMES, TL_BLEND = 540, 4


def events(run):
    return json.load(open(f"{REC}/{run}_events.json"))


def segs(run):
    """Every grasp of the run in order: dict(turn, real, item, f0, rel, f1, fell)."""
    out, t, cur = [], None, None
    for e in events(run):
        if e["ev"] == "turn":
            t = e["t"]
        elif e["ev"] == "approach":
            cur = dict(turn=t, real=e["run"] != "preview", item=e["item"], f0=e["f"], rel=None)
        elif e["ev"] == "release" and cur:
            cur["rel"] = e["f"]
        elif e["ev"] == "done" and cur:
            out.append(dict(cur, f1=e["f"], fell=e["fell"], result=e["result"]))
            cur = None
        elif e["ev"] == "handoff":
            out.append(dict(turn=t, real=True, item=e["item"], f0=e["f"], rel=e["f"], f1=e["f"] + 60, fell=[], result="handoff"))
    return out


def lapse(run):
    rows = [f for s in segs(run) if s["real"] for f in range(s["f0"], s["f1"])]
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, TL_FRAMES * TL_BLEND)]


def put(run, s):
    json.dump(dict(rec=f"{REC}/{run}.npz", out=OUT, shots=s), open(f"{REC}/shots_{run}.json", "w"))
    print(run, {x["name"]: len(x["rows"]) // x.get("blend", 1) for x in s})


def spec():
    hook = [s for s in segs("rule302") if s["real"]][6]
    assert hook["item"] == 19 and len(hook["fell"]) == 14, hook
    put("rule302", [dict(name="hook", rows=list(range(hook["f0"] + 60, hook["f1"], 3)), cam=[NEAR, NEAR], marks=[19]),
                    dict(name="tl_rule", rows=lapse("rule302"), blend=TL_BLEND, cam=[WIDE, WIDE])])
    if not os.path.exists(f"{REC}/opus302_events.json"):
        return
    o = segs("opus302")
    t6 = [s for s in o if s["turn"] == 6]
    p32 = next(s for s in t6 if not s["real"] and s["item"] == 32)
    p28 = next(s for s in t6 if not s["real"] and s["item"] == 28)
    x32 = next(s for s in t6 if s["real"])
    assert len(p28["fell"]) == 8 and not p32["fell"] and x32["item"] == 32 and not x32["fell"], (p32, p28, x32)
    t0 = next(e["f"] for e in events("opus302") if e["ev"] == "turn")
    put("opus302", [dict(name="wide", rows=[t0] * 165, cam=[WIDE, NEAR]),
                    dict(name="prev32", rows=list(range(p32["f0"], p32["rel"], 3)), cam=[WIDE, WIDE], marks=[32]),
                    dict(name="prev28", rows=list(range(p28["f0"], p28["f1"], 3)), cam=[WIDE, WIDE], marks=[28]),
                    dict(name="exec32", rows=list(range(x32["f0"], x32["rel"], 2)), cam=[NEAR, NEAR], marks=[32]),
                    dict(name="tl_opus", rows=lapse("opus302"), blend=TL_BLEND, cam=[WIDE, WIDE])])


def data():
    P = os.path.join(HERE, "public", "arm")
    os.makedirs(P, exist_ok=True)
    for w in ("Medium", "SemiBold", "Bold"):
        shutil.copy(f"{HERE}/node_modules/pretendard/dist/web/static/woff2/Pretendard-{w}.woff2", P)
    shutil.copy(f"{REPO}/data/agent_img/agent_opus_56vis_arm_302/t006.jpg", f"{P}/photo.jpg")
    out = {}
    for run in ("rule302", "opus302"):
        log = json.load(open(f"{REPO}/data/results_irregular/agent_replay_{run}_302.json"))["log"]
        real = [s for s in segs(run) if s["real"]]
        assert [s["item"] for s in real] == [e["id"] for e in log]
        for x in json.load(open(f"{REC}/shots_{run}.json"))["shots"]:
            n, bl = x["name"], x.get("blend", 1)
            c = json.load(open(f"{OUT}/{n}.json"))
            shutil.copy(f"{OUT}/{n}.mp4", P)
            out[n] = dict(frames=len(c["rows"]) // bl, marks=c["marks"])
            if n.startswith("tl_"):
                rows, cnt, fell, pk, hd = np.array(c["rows"]), [], set(), 0, 0
                for s, e in zip(real, log):
                    fell |= set(e.get("fell") or []) | set(e.get("fell_after") or [])
                    pk += e["result"] == "picked"
                    hd += e["result"] == "handoff"
                    cnt.append(dict(i=int(np.searchsorted(rows, s["f1"]) // bl), picked=pk, fell=len(fell), hand=hd))
                cnt[-1]["i"] = min(cnt[-1]["i"], TL_FRAMES - 1)
                out[n]["count"] = cnt
    w = json.load(open(f"{REPO}/viewer/run_opus56/wall_302.json", encoding="utf-8"))[6]
    json.dump(dict(shots=out, photo=w["marks"], saw=w["saw"], why=w["why"], items=len(w["marks"])),
              open(f"{HERE}/src/arm/arm.json", "w", encoding="utf-8"), ensure_ascii=False)
    print({k: (v["frames"], (v.get("count") or [None])[-1]) for k, v in out.items()})


{"spec": spec, "data": data}[sys.argv[1]]()
