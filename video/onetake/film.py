"""The film as numbers: which recorded pose, which camera and which state belongs to every frame. python film.py
  data\\ (export.py)  ->  assets\\film.json, assets\\*.bin (read by film.js)  +  shots.json (real-wall clips for sim\\u1_playback.py)
One camera path runs through the whole film; the renderer of the real wall and three.js get the same path, so both pictures match."""
import json
import os
import re

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "assets")
FPS, W, H, APERTURE = 30, 1920, 1080, 20.955
run = json.load(open(f"{DATA}/run.json", encoding="utf8"))
SENSOR = [-0.8, -3.1, 2.05, 0.02, 0.0, 1.27, 12.55]  # u1_rgbd.EYE, TGT; the photo is 958 px high in this frame


PHOTO = -0.9599  # joint 1 while the image is taken


class Tape:
    def __init__(self, name):
        d = np.load(f"{DATA}/{name}.npz")
        self.box, self.arm, self.name = d["boxes"], d["arm"], name
        self.ev = run["ev"][name]

    def picks(self):
        """Every grasp: dict(item, look (turn), f0, grip, held, rel, f1, result, fell) in 30 Hz poses."""
        out, cur, t, look = [], None, None, 0
        for e in self.ev:
            f = min(e["f"] // 2, len(self.box) - 1)
            if e["ev"] in ("look", "turn"):
                t, look = e["t"], f
                if e["ev"] == "look":  # the image is taken once the arm has swung aside
                    aside = np.flatnonzero(np.abs(self.arm[f:f + 300, 7] - PHOTO) < 0.01)
                    look = f + int(aside[0]) if len(aside) else f
            elif e["ev"] == "approach":
                cur = dict(t=t, look=look, item=e["item"], run=e["run"], f0=f)
            elif e["ev"] in ("grip", "held", "miss", "release"):
                cur[{"miss": "held", "release": "rel"}.get(e["ev"], e["ev"])] = f
            elif e["ev"] == "done":
                out.append(dict(cur, f1=f, result=e["result"], fell=e["fell"]))
            elif e["ev"] == "handoff":
                out.append(dict(t=t, look=look, item=e["item"], run="cell", f0=f, grip=f, held=f, rel=f, f1=f, result="handoff", fell=[]))
        return out


# KR210 joint origins (kr210.urdf), base turned 90 degrees on the platform
J = [((-0.00262, 0.00097586, 0.33099), "z"), ((0.35277, -0.037476, 0.4192), "y"), ((-9.8483e-05, -0.1475, 1.2499), "y"),
     ((0.95795, 0.184, -0.055059), "x"), ((0.542, 0, 0), "y"), ((0.1925, 0, 0), "x")]


def joints(a):
    """arm row (pad pose 7, joints 6, base y) -> base, six joints, tool0, as 8 points"""
    R, p = Rotation.from_euler("z", 90, degrees=True), np.array([0, a[13], 0.62])
    out = [p]
    for (o, ax), q in zip(J, a[7:13]):
        p = p + R.apply(o)
        R = R * Rotation.from_euler(ax, q)
        out.append(p)
    return np.array(out + [p + R.apply([0.0375, 0, 0])])


cell = Tape("cell")
C = cell.picks()
turn = {}
for p in C:
    turn[p["t"]] = p
turn[0]["fell_id"] = run["log"][0]["id"]
mind = {t: Tape(f"mind_{t:03d}") for t in (0, 5) if os.path.exists(f"{DATA}/mind_{t:03d}.npz")}


def preview(t, item, n=0):
    return [p for p in mind[t].picks() if p["item"] == item and p["result"] == "picked"][n]


F = []  # one dict per frame: w (real / mind), look, tape, i (pose), + marks
B = {}  # named beats: frame numbers


def beat(name):
    B[name] = len(F)


def add(secs, a, b=None, ease=None, **kw):
    """secs of film; the pose index runs from a to b. keep = (item, i): this item stays where it was at pose i from then on
    (the simulation takes a picked item off the pad one moment after the pull)"""
    n = int(round(secs * FPS))
    for k in range(n):
        u = k / max(1, n - 1)
        u = ease(u) if ease else u
        F.append(dict(kw, i=int(round(a + ((b if b is not None else a) - a) * u))))


smooth = lambda u: u * u * (3 - 2 * u)


PICKS = [[c["item"] for c in t if c["tool"] != "preview_grasp"][-1] for t in run["turns"]]


def build():
    t0, t5 = turn[0], turn[5]
    p41, p56, p11 = preview(0, 41), preview(5, 56), preview(5, 11)
    # the real wall, and the camera flies to the place where the sensor stands
    beat("in")
    add(1.8, t0["look"] - 56, w="real", look=0)
    add(2.5, t0["look"] - 56, t0["look"] + 4, w="real", look=0)
    add(1.7, t0["look"] + 4, w="real", look=0)
    beat("sweep")
    add(0.9, t0["look"], w="real", look=0)
    beat("points")
    add(4.8, p41["f0"], w="mind", look=0, tape="mind_000", show="points")
    beat("tag")
    add(4.4, p41["f0"], w="mind", look=0, tape="mind_000", show="tag")
    beat("rise")
    add(4.3, p41["f0"], w="mind", look=0, tape="mind_000", show="rise")
    # try it in the head
    beat("try41")
    add(1.0, p41["f0"], w="mind", look=0, tape="mind_000", show="box", pick=41)
    add(1.5, p41["f0"], p41["grip"], w="mind", look=0, tape="mind_000", show="box", pick=41, arm=1)
    beat("try41pull")
    add(2.0, p41["grip"], p41["rel"], w="mind", look=0, tape="mind_000", show="box", pick=41, arm=1)
    beat("try41ok")
    add(1.1, p41["rel"], w="mind", look=0, tape="mind_000", show="box", pick=41, arm=1)
    beat("back41")
    add(0.6, p41["rel"], p41["grip"], ease=smooth, w="mind", look=0, tape="mind_000", show="box", pick=41, arm=1)
    # and for real
    beat("real41")
    pull = dict(w="real", look=0, pick=41, keep=(t0["fell_id"], t0["rel"] - 1))
    add(2.7, t0["grip"], t0["rel"] + 22, **pull)
    beat("fell41")
    add(1.6, t0["rel"] + 22, t0["rel"] + 62, **pull)
    # look again, five times
    beat("again")
    for t in range(1, 6):
        beat(f"look{t}")
        n = 0.3 if t == 1 else 0  # the line runs over the real wall first
        add(n, t0["rel"] + 62, w="mind", look=t, tape=None, show="again", under=pull["keep"])
        add((0.85 if t < 5 else 1.0) - n, 0, w="mind", look=t, tape=None, show="again")
    # 56: six fall. 11: none.
    beat("try56")
    m = dict(w="mind", look=5, tape="mind_005", show="box")
    add(0.9, p56["f0"], pick=56, **m)
    add(0.6, p56["grip"] - 18, p56["grip"], pick=56, arm=1, **m)
    beat("try56pull")
    k56 = (56, p56["rel"] - 1)
    add(2.5, p56["grip"], p56["rel"] + 26, pick=56, arm=1, keep=k56, **m)
    add(0.7, p56["rel"] + 26, pick=56, arm=1, keep=k56, **m)
    beat("back56")
    add(0.6, p56["rel"] + 26, p56["grip"], ease=smooth, pick=56, arm=1, keep=k56, **m)
    beat("try11")
    add(0.8, p11["f0"], pick=11, **m)
    add(0.5, p11["grip"] - 15, p11["grip"], pick=11, arm=1, **m)
    beat("try11pull")
    add(1.8, p11["grip"], p11["rel"], pick=11, arm=1, **m)
    beat("real11")
    add((t5["rel"] - t5["grip"]) / FPS / 1.3, t5["grip"], t5["rel"], w="real", look=5, pick=11)
    beat("fast")
    for k, t in enumerate(range(6, 48)):
        p = turn[t]
        beat(f"turn{t}")
        pick = PICKS[t]
        if p["result"] == "handoff":
            if t == 43:
                beat("hand")
                add(3.4, p["f0"] - 2, w="real", look=t, pick=pick, hand=1)
            add(0.3, p["f0"] + 2, min(p["f0"] + 12, len(cell.box) - 1), w="real", look=t)
            continue
        d = max(0.17, 1.5 * 0.80 ** k)
        if d > 0.5:
            add(0.35 * d, p["look"], w="real", look=t, pick=pick, scan=1)
        a = max(p["f0"], p["grip"] - 12)
        add(0.65 * d if d > 0.5 else d, a, p["rel"] - 1, w="real", look=t, pick=pick, run=1)
    beat("end")
    add(15.0, len(cell.box) - 1, w="real", look=48)
    beat("stop")


# camera keys: (beat, seconds after it, [eye, target, focal]); a key without a move in between holds
PULL = [-1.75, -3.55, 2.45, -0.28, 0.0, 1.2, 13.8]
KEYS = [("in", 0, [-3.0, -7.4, 3.5, -0.2, -1.4, 1.35, 13.0]), ("in", 2.0, [-2.3, -5.6, 2.9, -0.1, -0.6, 1.3, 12.8]),
        ("sweep", -0.3, SENSOR), ("points", 0.2, SENSOR),
        ("points", 2.9, [1.75, -2.5, 1.95, -0.55, 0.1, 1.15, 13.0]), ("tag", 0.0, [1.45, -2.75, 1.8, -0.55, 0.1, 1.15, 13.0]),
        ("tag", 3.4, [-0.1, -3.0, 1.6, -0.5, 0.1, 1.2, 13.0]), ("rise", 0.4, [0.3, -3.05, 1.9, -0.5, 0.1, 1.15, 13.0]),
        ("rise", 2.6, [2.75, -1.75, 2.6, -0.4, 0.2, 1.1, 14.0]), ("rise", 3.8, [2.75, -1.8, 2.6, -0.4, 0.2, 1.1, 14.0]),
        ("try41", 1.5, PULL), ("look1", 0.4, PULL),
        ("try56", 0.3, [-1.5, -3.2, 2.35, -0.45, 0.1, 1.1, 14.5]), ("back56", 0.3, [-1.5, -3.2, 2.35, -0.5, 0.1, 1.1, 14.5]),
        ("try11pull", 0, [-1.7, -3.35, 2.5, -0.6, 0.0, 1.2, 14.5]), ("fast", 0, [-1.7, -3.35, 2.5, -0.55, 0.0, 1.1, 14.5]),
        ("turn12", 0, [-1.5, -3.3, 2.4, -0.4, 0.0, 0.85, 14.5]),
        ("hand", 0.4, [-1.0, -2.75, 1.75, -0.05, -0.1, 0.5, 15.5]), ("hand", 3.4, [-0.95, -2.7, 1.7, -0.05, -0.1, 0.5, 15.5]),
        ("end", 0.6, [-1.15, -3.1, 1.9, -0.1, 0.0, 0.7, 14.5]), ("end", 5.4, [-2.7, -6.6, 3.2, 0.05, -1.45, 0.95, 13.0]), ("end", 15.0, [-2.85, -6.9, 3.3, 0.05, -1.45, 0.95, 13.0])]


def camera(n):
    f = np.array([B[b] + s * FPS for b, s, _ in KEYS])
    assert (np.diff(f) > 0).all(), [(k[0], x) for k, x in zip(KEYS, f)]
    return PchipInterpolator(f, np.array([k[2] for k in KEYS], float), axis=0)(np.clip(np.arange(n), 0, f[-1]))


# what the robot thinks: (from beat, seconds, to beat, seconds, words, style). *orange* _red_, | = a new line
TEXT = [("in", 0.3, "in", 3.15, "Last time, I was told|where every box was.", ""),
        ("in", 3.25, "sweep", 0.1, "Now: one camera, a whole arm,|and *Claude Opus 5.6*.", ""),
        ("points", 0.2, "points", 2.3, "One picture.", ""), ("points", 2.4, "tag", 0.0, "And how far away|each dot is.", ""),
        ("tag", 0.2, "tag", 1.75, "*That's* one. *That's* one.", ""), ("tag", 1.9, "rise", 0.1, "Forty-three.", "big"),
        ("rise", 0.15, "rise", 2.35, "I can't see|how deep they go.", ""), ("rise", 2.45, "try41", -0.05, "Say 45 centimetres.", ""),
        ("try41", 0.1, "try41ok", -0.2, "What if I pull *41*?", ""), ("try41ok", -0.1, "real41", -0.02, "Nothing falls.", "cut"),
        ("real41", 0.1, "real41", 1.7, "So I pull it.", "ink"), ("fell41", -0.35, "again", 0.0, "_Eleven fall._", "big ink cut"),
        ("again", 0.1, "try56", -0.1, "Look again.", ""),
        ("try56", 0.1, "try56pull", 1.4, "*56*?", "big"), ("try56pull", 1.5, "back56", 0.1, "_Six fall._ No.", "big"),
        ("try11", 0.0, "try11pull", 0.7, "*11*?", "big"), ("try11pull", 0.8, "real11", -0.02, "None. Go.", "big cut"),
        ("fast", 0.0, "turn8", 0.0, "Look. Try. Pull.", "ink"), ("turn8", 0.1, "hand", 0.0, "Again.", "ink"),
        ("hand", 0.1, "hand", 3.65, "I can't get a grip on *this one*.|A person takes it.", ""),
        ("end", 0.3, "end", 3.1, "Same wall last time:|eighteen left to a person.", ""), ("end", 3.2, "end", 5.0, "Today, *two*.", "big"),
        ("end", 5.1, "end", 7.6, "And *two* rolled away,|out of my sight.", ""),
        ("end", 7.7, "end", 10.4, "Five walls with the answers:|175 out, 8 fell.", ""), ("end", 10.5, "stop", 0.0, "With one camera:|*167* out, _66 fell._", "cut")]
# the line under a line: whose numbers these are
NOTES = [("end", 0.7, "end", 3.1, "Claude Opus 5.5: 25 out, 6 fell."), ("end", 3.5, "end", 5.0, "40 out, 20 fell."),
         ("end", 8.1, "end", 10.4, "GPT-6 Astra, 212 boxes."), ("end", 10.9, "stop", 0.0, "Claude Opus 5.6, 212 boxes. One run per wall, simulated, not yet on a real robot.")]


def words(s):
    """'*41*?' -> spans; every word enters on its own"""
    out = []
    for part in s.split("|"):
        w = []
        for x in part.split(" "):
            c = {"*": " pick", "_": " fall"}.get(x[0], "")
            w.append((x.replace("*", "").replace("_", ""), c))
        out.append(w)
    return "<br />".join(" ".join(f'<span class="w{c}">{x}</span>' for x, c in w) for w in out)


def red(s):
    """marks that span several words -> one mark per word"""
    return re.sub(r"([*_])(.+?)\1", lambda m: " ".join(m[1] + w for w in m[2].split(" ")), s)


def page(shots, stand):
    at = lambda b, s: round(B[b] / FPS + s, 3)
    clips = "\n".join(f'      <video id="{s["name"]}" class="clip real" src="assets/{s["name"]}.mp4" data-start="{s["start"] / FPS:.4f}" data-duration="{s["frames"] / FPS:.4f}" '
                      f'data-track-index="0" muted playsinline></video>' for s in shots) if not stand else ""
    shades = "\n".join(f'      <div id="shade_{k}" class="clip shade {side}" data-start="{at(a, 0)}" data-duration="{round(at(b, 0) - at(a, 0), 3)}" data-track-index="{track}"></div>'
                       for k, (a, b, side, track) in enumerate((("in", "points", "left", 1), ("hand", "stop", "left", 1), ("fast", "end", "right", 4))))
    lines = []
    for k, (a, x, b, y, s, st) in enumerate(TEXT):
        t0, t1 = at(a, x), at(b, y)
        assert t1 - t0 > 0.5, (s, t0, t1)
        lines.append(f'      <p id="line_{k}" class="clip line {st.replace("cut", "").strip()}" data-start="{t0}" data-duration="{round(t1 - t0, 3)}" data-track-index="2"'
                     f'{" data-cut=1" if "cut" in st else ""}>{words(red(s))}</p>')
    a, b = at("fast", 0.0), at("end", 0.0)
    lines.append(f'      <div id="tally" class="clip tally" data-start="{a}" data-duration="{round(b - a, 3)}" data-track-index="3"><b id="n_out">0</b><span>out</span><b id="n_fell">0</b><span>fell</span><b id="n_hand">0</b><span>for a person</span></div>')
    for k, (a, x, b, y, t) in enumerate(NOTES):
        t0, t1 = at(a, x), at(b, y)
        lines.append(f'      <p id="note_{k}" class="clip line small" data-start="{t0}" data-duration="{round(t1 - t0, 3)}" data-track-index="3"{" data-cut=1" if b == "stop" else ""}>{words(t)}</p>')
    lines.append(f'      <audio id="sound" src="sound.mp3" data-start="0" data-duration="{len(F) / FPS:.4f}" data-track-index="5" data-volume="1"></audio>')
    h = open(f"{HERE}/page.tpl", encoding="utf8").read()
    for k, v in dict(STAND="1" if stand else "0", DUR=f"{len(F) / FPS:.4f}", CLIPS=clips, SHADES=shades, LINES="\n".join(lines)).items():
        h = h.replace(f"@{k}@", v)
    open(f"{HERE}/index.html", "w", encoding="utf8").write(h)


def main():
    build()
    n = len(F)
    cam = camera(n)
    os.makedirs(OUT, exist_ok=True)
    looks = {int(k): v for k, v in run["looks"].items()}
    M = 48  # item slots per frame
    pose, arm = np.zeros((n, M, 7), "i2"), np.zeros((n, 8 * 3 + 7), "f4")
    for k, f in enumerate(F):
        if f["w"] == "real":
            t_, order = cell, [b["id"] for b in run["truth"]]
        else:
            t_, order = (mind[f["look"]], [o["id"] for o in looks[f["look"]]]) if f.get("tape") else (None, None)
        if t_:
            pose[k, :t_.box.shape[1]] = t_.box[f["i"]]
            if f.get("keep") and f["i"] > f["keep"][1]:
                j = order.index(f["keep"][0])
                pose[k, j] = t_.box[f["keep"][1], j]
        if t_:
            a = t_.arm[f["i"]]
            arm[k] = np.r_[joints(a).ravel(), a[:7]]
    pose.tofile(f"{OUT}/pose.bin")
    arm.astype("f4").tofile(f"{OUT}/arm.bin")
    cam.astype("f4").tofile(f"{OUT}/cam.bin")
    for t in range(6):
        if os.path.exists(f"{DATA}/look_{t:03d}.npz"):
            d = np.load(f"{DATA}/look_{t:03d}.npz")
            L = (d["rgb"].astype(float) @ [0.299, 0.587, 0.114]).round().astype("u1")
            np.concatenate([d["p"].astype("<i2").view("u1").reshape(-1, 6), L[:, None], d["item"][:, None]], 1).tofile(f"{OUT}/look_{t}.bin")
    for t, L in looks.items():
        for o in L:
            R, (w, d_, h) = np.array(o.pop("R")), o["size"]
            if o["kind"] == "tube":  # as u1_sim_cl.build_twin: long axis along z when it stands, along y when it lies
                o["kind"] = "cyl_v"
                if abs(R[2, 2]) < 0.7:
                    R, o["size"], o["kind"] = np.column_stack([R[:, 0], R[:, 2], -R[:, 1]]), [w, h, w], "cyl_h"
            q = Rotation.from_matrix(R).as_quat()
            o["q"] = [round(float(v), 4) for v in q[[3, 0, 1, 2]]]
    S = []  # runs of equal state
    for k, f in enumerate(F):
        s = {x: f.get(x) for x in ("w", "look", "show", "pick", "arm", "hand", "scan", "run", "under") if f.get(x) is not None}
        if not S or S[-1]["s"] != s:
            S.append(dict(f=k, s=s))
    score = []  # after every turn: out, fallen so far, for a person
    out, fell, hand = 0, set(), 0
    for t in range(48):
        for e in [e for e in run["log"] if e.get("t") == t]:
            out += e["result"] == "picked"
            hand += e["result"] == "handoff"
            fell |= set(e.get("fell") or []) | set(e.get("fell_after") or [])
        score.append([out, len(fell), hand])
    json.dump(dict(fps=FPS, n=n, slots=M, beats=B, states=S, truth=run["truth"], looks=looks, score=score, picks=PICKS,
                   fell={"56": preview(5, 56)["fell"], "41r": turn[0]["fell"]}, total=run["total"]), open(f"{OUT}/film.json", "w"), separators=(",", ":"))
    # clips of the real wall: one per unbroken stretch
    shots, k = [], 0
    shown = lambda f: f["w"] == "real" or "under" in f
    while k < n:
        if not shown(F[k]):
            k += 1
            continue
        a = k
        while k < n and shown(F[k]) and (k == a or k not in (B["fast"], B["hand"])):
            k += 1
        blend = 8 if a == B["fast"] else 1  # the time lapse needs motion blur
        rows, path = [], []
        for j in range(a, k):
            i0, i1 = F[j]["i"], F[j + 1]["i"] if j + 1 < k and F[j + 1]["look"] == F[j]["look"] else F[j]["i"]
            for u in range(blend):
                rows.append(int(cell_rows[int(round(i0 + (i1 - i0) * u / blend))]))
                path.append([[round(float(v), 4) for v in cam[j][:3]], [round(float(v), 4) for v in cam[j][3:6]], round(float(cam[j][6]), 3)])
        keep = sorted({(f_["keep"][0], int(cell_rows[f_["keep"][1]])) for f_ in F[a:k] if f_["w"] == "real" and f_.get("keep")})
        shots.append(dict(name=f"real_{len(shots)}", start=a, frames=k - a, rows=rows, blend=blend, path=path, keep=keep, sub=2 if blend > 1 else SUB))
    json.dump(dict(rec="", out="", shots=shots), open(f"{HERE}/shots.json", "w"), separators=(",", ":"))
    page(shots, not all(os.path.exists(f"{OUT}/{s['name']}.mp4") for s in shots))
    print("frames", n, f"{n / FPS:.1f} s", {k: round(v / FPS, 2) for k, v in B.items() if not k.startswith("turn")})
    print("real", [(s["name"], round(s["start"] / FPS, 2), round(s["frames"] / FPS, 2)) for s in shots], "score", score[-1])


SUB = 4
cell_rows = np.load(f"{DATA}/cell.npz")["rows"]
if __name__ == "__main__":
    main()
