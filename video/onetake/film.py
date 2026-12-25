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
REPO = os.path.dirname(os.path.dirname(HERE))
DATA, OUT, RESULTS = os.path.join(HERE, "data"), os.path.join(HERE, "assets"), os.path.join(REPO, "data", "results_irregular")
FPS, W, H, APERTURE = 30, 1920, 1080, 20.955
run = json.load(open(f"{DATA}/run.json", encoding="utf8"))
SENSOR = [-0.8, -3.1, 2.05, 0.02, 0.0, 1.27, 12.55]  # u1_rgbd.EYE, TGT; the photo is 958 px high in this frame


PHOTO = -0.9599  # joint 1 while the image is taken

# the opening: five walls, two deciders, ten walls emptied at the same time (race.py renders the picture, 1316 x 792)
SEEDS, RACE = range(300, 305), 225  # frames from full to empty
ROWS = dict(rule=("agent_ruleprev_seefull", "A fixed rule"), opus=("agent_opus_56see", "Claude Opus 5.6"))
TILE, GAP, GRID = (252, 388), (14, 16), (492, 180)  # px, px between, top left corner
RACE_CAM = [-2.2, -5.0, 3.1, -0.12, -0.25, 1.05, 14.6]  # of the full frame; a tile is the middle of it


def moments(run_, seed):
    """The run as a list of steps, one per decision that was carried out, with the score after it: out, fallen so far, for a person."""
    out, fell, hand, s = 0, set(), 0, []
    for e in json.load(open(f"{RESULTS}/{run_}_{seed}.json", encoding="utf8"))["log"]:
        out += e["result"] == "picked"
        hand += e["result"] == "handoff"
        fell |= set(e.get("fell") or []) | set(e.get("fell_after") or [])
        s.append([out, len(fell), hand])
    return s


def race_score():
    """[row][wall][frame] -> out, fell, person. Every wall takes the same time, whatever its number of steps."""
    all_ = []
    for run_, _ in ROWS.values():
        row = []
        for seed in SEEDS:
            m = [[0, 0, 0]] + moments(run_, seed)
            row.append([m[int(k / (RACE - 1) * (len(m) - 1) + 0.4)] for k in range(RACE)])  # a box counts once it is off the wall
        all_.append(row)
    return all_


def total(run_):
    return np.sum([moments(run_, s)[-1] for s in SEEDS], 0).tolist()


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


# seconds for a turn of the time lapse: it stops where a reason is worth reading
PACE = {6: 2.0, 7: 0.9, 8: 0.7, 9: 0.55, 10: 0.45, 11: 0.35, 12: 1.7, 24: 1.7, 40: 2.5}
RISK = {40: [95, 112]}  # what turn 40 would have taken first, and what would have fallen then
PICKS = [[c["item"] for c in t if c["tool"] != "preview_grasp"][-1] for t in run["turns"]]


def build():
    t0, t5 = turn[0], turn[5]
    p41, p56, p11 = preview(0, 41), preview(5, 56), preview(5, 11)
    # who decides better? ten walls at once, then back to the start and into one of them
    beat("race")
    add(RACE / FPS, 0, RACE - 1, w="race")
    beat("result")
    add(3.0, RACE - 1, w="race")
    beat("rewind")
    add(0.9, RACE - 1, 0, w="race")
    beat("dive")
    add(0.6, t0["look"] - 56, w="real", look=0)
    # the real wall, and the camera flies to the place where the sensor stands
    beat("in")
    add(1.5, t0["look"] - 56, w="real", look=0)
    add(2.2, t0["look"] - 56, t0["look"] + 4, w="real", look=0)
    add(2.4, t0["look"] + 4, w="real", look=0)
    beat("sweep")
    add(0.9, t0["look"], w="real", look=0)
    beat("points")
    add(6.1, p41["f0"], w="mind", look=0, tape="mind_000", show="points")
    beat("tag")
    add(4.4, p41["f0"], w="mind", look=0, tape="mind_000", show="tag")
    beat("rise")
    add(4.3, p41["f0"], w="mind", look=0, tape="mind_000", show="rise")
    # which one first? the rule goes down its list, the model looks
    beat("rule0")
    add(4.9, p41["f0"], w="mind", look=0, tape="mind_000", show="rule")
    beat("mine")
    add(2.0, p41["f0"], w="mind", look=0, tape="mind_000", show="box")
    beat("mine41")
    add(2.7, p41["f0"], w="mind", look=0, tape="mind_000", show="box", pick=41)
    # try it in the head
    beat("try41")
    add(0.7, p41["f0"], w="mind", look=0, tape="mind_000", show="box", pick=41)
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
    beat("wrong")
    add(1.6, t0["rel"] + 62, **pull)
    # look again, five times
    beat("again")
    for t in range(1, 6):
        beat(f"look{t}")
        n = 0.3 if t == 1 else 0  # the line runs over the real wall first
        add(n, t0["rel"] + 62, w="mind", look=t, tape=None, show="again", under=pull["keep"])
        add((0.85 if t < 5 else 1.0) - n, 0, w="mind", look=t, tape=None, show="again")
    # 56: six fall. 21: no way for the arm. 11: none.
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
    beat("try21")
    add(1.5, p11["f0"], pick=21, **m)
    beat("try11")
    add(0.8, p11["f0"], pick=11, **m)
    add(0.5, p11["grip"] - 15, p11["grip"], pick=11, arm=1, **m)
    beat("try11pull")
    add(1.8, p11["grip"], p11["rel"], pick=11, arm=1, **m)
    beat("real11")
    add((t5["rel"] - t5["grip"]) / FPS / 1.3, t5["grip"], t5["rel"], w="real", look=5, pick=11)
    beat("fast")
    for t in range(6, 48):
        p = turn[t]
        beat(f"turn{t}")
        pick = PICKS[t]
        if p["result"] == "handoff":
            if t == 43:
                beat("hand")
                add(3.4, p["f0"] - 2, w="real", look=t, pick=pick, hand=1)
            add(0.3, p["f0"] + 2, min(p["f0"] + 12, len(cell.box) - 1), w="real", look=t)
            continue
        d = PACE.get(t, 0.2 if t < 24 else 0.17)
        if d > 0.5:
            add(0.45 * d, p["look"], w="real", look=t, pick=pick, scan=1, **({"risk": RISK[t]} if t in RISK else {}))
        a = max(p["f0"], p["grip"] - 12)
        add(0.55 * d if d > 0.5 else d, a, p["rel"] - 1, w="real", look=t, pick=pick, run=1)
    beat("end")
    add(16.5, len(cell.box) - 1, w="real", look=48)
    beat("stop")


# camera keys: (beat, seconds after it, [eye, target, focal]); a key without a move in between holds
FACE = [-0.8, -3.6, 1.8, -0.8, 0.1, 1.12, 13.0]
PULL = [-1.75, -3.55, 2.45, -0.28, 0.0, 1.2, 13.8]
KEYS = [("race", 0, RACE_CAM), ("in", 0.1, RACE_CAM), ("in", 1.7, [-2.0, -4.9, 2.8, -0.1, -0.5, 1.25, 13.6]),
        ("sweep", -0.3, SENSOR), ("points", 0.2, SENSOR),
        ("points", 3.4, [1.75, -2.5, 1.95, -0.55, 0.1, 1.15, 13.0]), ("tag", 0.0, [1.45, -2.75, 1.8, -0.55, 0.1, 1.15, 13.0]),
        ("tag", 3.4, [-0.1, -3.0, 1.6, -0.5, 0.1, 1.2, 13.0]), ("rise", 0.4, [0.3, -3.05, 1.9, -0.5, 0.1, 1.15, 13.0]),
        ("rise", 2.6, [2.75, -1.75, 2.6, -0.4, 0.2, 1.1, 14.0]), ("rise", 3.8, [2.75, -1.8, 2.6, -0.4, 0.2, 1.1, 14.0]),
        ("rule0", 1.0, FACE), ("mine41", 2.1, FACE), ("try41", 1.2, PULL), ("look1", 0.4, PULL),
        ("try56", 0.3, [-1.5, -3.2, 2.35, -0.45, 0.1, 1.1, 14.5]), ("back56", 0.3, [-1.5, -3.2, 2.35, -0.5, 0.1, 1.1, 14.5]),
        ("try11pull", 0, [-1.7, -3.35, 2.5, -0.6, 0.0, 1.2, 14.5]), ("fast", 0, [-1.7, -3.35, 2.5, -0.55, 0.0, 1.1, 14.5]),
        ("turn12", 0, [-1.5, -3.3, 2.4, -0.4, 0.0, 0.85, 14.5]),
        ("hand", 0.4, [-1.0, -2.75, 1.75, -0.05, -0.1, 0.5, 15.5]), ("hand", 3.4, [-0.95, -2.7, 1.7, -0.05, -0.1, 0.5, 15.5]),
        ("end", 0.6, [-1.15, -3.1, 1.9, -0.1, 0.0, 0.7, 14.5]), ("end", 5.4, [-2.7, -6.6, 3.2, 0.05, -1.45, 0.95, 13.0]), ("end", 16.5, [-2.85, -6.9, 3.3, 0.05, -1.45, 0.95, 13.0])]


def camera(n):
    f = np.array([B[b] + s * FPS for b, s, _ in KEYS])
    assert (np.diff(f) > 0).all(), [(k[0], x) for k, x in zip(KEYS, f)]
    return PchipInterpolator(f, np.array([k[2] for k in KEYS], float), axis=0)(np.clip(np.arange(n), 0, f[-1]))


# what the robot thinks: (from beat, seconds, to beat, seconds, words, style). *orange* _red_, | = a new line
TEXT = [("race", 0.1, "race", 2.5, "Five walls. 212 boxes.", "top"), ("race", 2.6, "race", 4.9, "Same camera. Same arm.", "top"),
        ("race", 5.0, "result", -0.05, "Only who decides is different.", "top"), ("result", 0.0, "rewind", -0.4, "*27* more out. More on every wall.", "top"),
        ("rewind", -0.35, "dive", 0.4, "How? From the start.", "top"),
        ("in", 0.2, "in", 2.75, "Last time, I was told|where every box was.", ""),
        ("in", 2.85, "sweep", 0.1, "Now: one camera, a whole arm,|and *Claude Opus 5.6*.", ""),
        ("points", 0.2, "points", 2.1, "One picture.", ""), ("points", 2.2, "points", 4.2, "And how far away|each dot is.", ""),
        ("points", 4.3, "tag", 0.0, "That's all I get.", ""),
        ("tag", 0.2, "tag", 1.75, "*That's* one. *That's* one.", ""), ("tag", 1.9, "rise", 0.1, "Forty-three.", "big"),
        ("rise", 0.15, "rise", 2.35, "I can't see|how deep they go.", ""), ("rise", 2.45, "rule0", -0.05, "Say 45 centimetres.", ""),
        ("rule0", 0.05, "rule0", 2.6, "Which one first?|A rule starts at the top.", ""), ("rule0", 2.7, "mine", 0.0, "On the ninth try,|*this one*.", ""),
        ("mine", 0.1, "mine41", 0.0, "I look at the whole wall.", ""), ("mine41", 0.1, "try41", 0.0, "*41*. It stands straight.|Nothing on top.", ""),
        ("try41", 0.1, "try41ok", -0.2, "What if I pull *41*?", ""), ("try41ok", -0.1, "real41", -0.02, "Nothing falls.", "cut"),
        ("real41", 0.1, "real41", 1.7, "So I pull it.", "ink"), ("fell41", -0.35, "wrong", 0.0, "_Eleven fall._", "big ink cut"),
        ("wrong", 0.05, "again", 0.0, "In my head,|none did.", "ink cut"),
        ("again", 0.1, "try56", -0.1, "Look again.", ""),
        ("try56", 0.1, "try56pull", 1.4, "*56*?", "big"), ("try56pull", 1.5, "back56", 0.1, "_Six fall._ No.", "big"),
        ("try21", -0.1, "try11", -0.1, "*21*? No way through.", ""),
        ("try11", 0.0, "try11pull", 0.7, "*11*?", "big"), ("try11pull", 0.8, "real11", -0.02, "None. Go.", "big cut"),
        ("fast", 0.0, "turn7", 0.3, "Now *56*,|five cm right.", "ink"), ("turn7", 0.4, "turn12", -0.1, "Look. Try. Pull.", "ink"),
        ("turn12", 0.0, "turn13", 0.5, "*66* slipped.|Once more.", "ink"), ("turn24", -0.1, "turn25", 0.5, "*70* is in the way.|It goes first.", ""),
        ("turn40", -0.1, "hand", 0.0, "Pull *95*: _112 falls._|So *101*.", ""),
        ("hand", 0.1, "hand", 3.65, "I can't get a grip on *this one*.|A person takes it.", ""),
        ("end", 0.3, "end", 3.1, "Same wall last time:|eighteen left to a person.", ""), ("end", 3.2, "end", 5.0, "Today, *two*.", "big"),
        ("end", 5.1, "end", 7.6, "And *two* rolled away,|out of my sight.", ""),
        ("end", 7.7, "end", 10.4, "Five walls with the answers:|175 out, 8 fell.", ""), ("end", 10.5, "stop", 0.0, "With one camera:", "over cut")]
# the line under a line: whose numbers these are
NOTES = [("race", 0.6, "rewind", 0.0, "Both may try a pull in their head first: @tries@ tries. One run per wall, simulated."),
         ("end", 0.7, "end", 3.1, "Claude Opus 5.5: 25 out, 6 fell."), ("end", 3.5, "end", 5.0, "40 out, 20 fell."),
         ("end", 8.1, "end", 10.4, "GPT-6 Astra, 212 boxes."), ("end", 12.4, "stop", 0.0, "212 boxes. One run per wall, simulated, not yet on a real robot.")]
# the last picture: one thing added at a time
LADDER = [("agent_ikrule_see", "The rule, no tries"), ("agent_ruleprev_seefull", "The rule, with tries"), ("agent_opus_56see", "Claude Opus 5.6, with tries")]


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
    video = lambda name, start, frames, track, cls: (f'<video id="{name}" class="clip {cls}" src="assets/{name}.mp4" data-start="{start / FPS:.4f}" '
                                                     f'data-duration="{frames / FPS:.4f}" data-track-index="{track}" muted playsinline></video>')
    clips = [] if stand else [f'      {video(s["name"], s["start"], s["frames"], 0, "real")}' for s in shots]
    if clips:  # the first one grows out of its tile
        clips[0] = f'      <div id="dive">{clips[0].strip()}</div>'
    if os.path.exists(f"{OUT}/race.mp4"):
        clips.insert(0, f'      {video("race", 0, B["in"], 6, "race")}')
    clips = "\n".join(clips)
    shades = "\n".join(f'      <div id="shade_{k}" class="clip shade {side}" data-start="{at(a, x)}" data-duration="{round(at(b, 0) - at(a, x), 3)}" data-track-index="{track}"></div>'
                       for k, (a, x, b, side, track) in enumerate((("in", 0, "points", "left wide", 1), ("turn14", 0, "end", "left", 1), ("end", 0, "stop", "left wide", 1), ("fast", 0, "end", "right", 4), ("end", 10.4, "stop", "low", 6))))
    lines = []
    for k, (a, x, b, y, s, st) in enumerate(TEXT):
        t0, t1 = at(a, x), at(b, y)
        assert t1 - t0 > 0.5, (s, t0, t1)
        lines.append(f'      <p id="line_{k}" class="clip line {st.replace("cut", "").strip()}" data-start="{t0}" data-duration="{round(t1 - t0, 3)}" data-track-index="2"'
                     f'{" data-cut=1" if "cut" in st else ""}>{words(red(s))}</p>')
    a, b = at("fast", 0.0), at("end", 0.0)
    lines.append(f'      <div id="tally" class="clip tally" data-start="{a}" data-duration="{round(b - a, 3)}" data-track-index="3"><b id="n_out">0</b><span>out</span><b id="n_fell">0</b><span>fell</span><b id="n_hand">0</b><span>for a person</span></div>')
    a, b = at("race", 0.0), at("in", 0.0)
    for k, (key, (run_, name)) in enumerate(ROWS.items()):
        y = GRID[1] + k * (TILE[1] + GAP[1])
        lines.append(f'      <div id="side_{key}" class="clip side" style="top: {y}px" data-start="{a}" data-duration="{round(b - a, 3)}" data-track-index="{7 + k}"><h2{" class=pick" if key == "opus" else ""}>{name}</h2>'
                     f'<p class="out"><b>0</b> out</p><p class="fell"><b>0</b> fell</p><p><b>0</b> for a person</p></div>')
        for j, seed in enumerate(SEEDS):
            n = json.load(open(f"{RESULTS}/{run_}_{seed}.json", encoding="utf8"))["n_boxes"]
            lines.append(f'      <p id="wall_{key}_{j}" class="clip wall" style="left: {GRID[0] + j * (TILE[0] + GAP[0])}px; top: {y + TILE[1] - 50}px" data-start="{a}" data-duration="{round(b - a, 3)}" data-track-index="{10 + 5 * k + j}"><b>0</b>/{n}</p>')
    t0, t1 = at("end", 10.9), at("stop", 0)
    rows = "".join(f'<span class="cell{" pick" if k == 2 else ""}">{name}</span><b class="cell">{o}</b><span class="cell">out</span><b class="cell fall">{f}</b><span class="cell fall">fell</span><b class="cell">{h}</b><span class="cell">for a person</span>'
                   for k, (run_, name) in enumerate(LADDER) for o, f, h in [total(run_)])
    lines.append(f'      <div id="ladder" class="clip ladder" data-start="{t0}" data-duration="{round(t1 - t0, 3)}" data-track-index="9">{rows}</div>')
    tries = [sum(json.load(open(f"{RESULTS}/{r}_{s}.json", encoding="utf8"))["n_preview"] for s in SEEDS) for r, _ in ROWS.values()]
    for k, (a, x, b, y, t) in enumerate(NOTES):
        t = t.replace("@tries@", " and ".join(f"{v:,}" for v in tries))
        t0, t1 = at(a, x), at(b, y)
        lines.append(f'      <p id="note_{k}" class="clip line small" data-start="{t0}" data-duration="{round(t1 - t0, 3)}" data-track-index="3"{" data-cut=1" if b == "stop" else ""}>{words(t)}</p>')
    lines.append(f'      <audio id="sound" src="sound.mp3" data-start="0" data-duration="{len(F) / FPS:.4f}" data-track-index="5" data-volume="1"></audio>')
    h = open(f"{HERE}/page.tpl", encoding="utf8").read()
    gw, gh = 5 * TILE[0] + 4 * GAP[0], 2 * TILE[1] + GAP[1]
    for k, v in dict(GX=GRID[0], GY=GRID[1], GW=gw, GH=gh, TW=TILE[0], TH=TILE[1], DY=GRID[1] + TILE[1] + GAP[1],
                     AT=json.dumps({b: at(b, 0) for b in ("dive", "in")}), STAND="1" if stand else "0", DUR=f"{len(F) / FPS:.4f}", CLIPS=clips, SHADES=shades, LINES="\n".join(lines)).items():
        h = h.replace(f"@{k}@", str(v))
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
        s = {x: f.get(x) for x in ("w", "look", "show", "pick", "arm", "hand", "scan", "run", "under", "risk") if f.get(x) is not None}
        if not S or S[-1]["s"] != s:
            S.append(dict(f=k, s=s))
    score = []  # after every turn: out, fallen so far, for a person
    out, fell, hand = 0, set(), 0
    for t in range(48):  # as moments(), by turn
        for e in [e for e in run["log"] if e.get("t") == t]:
            out += e["result"] == "picked"
            hand += e["result"] == "handoff"
            fell |= set(e.get("fell") or []) | set(e.get("fell_after") or [])
        score.append([out, len(fell), hand])
    json.dump(dict(fps=FPS, n=n, slots=M, beats=B, states=S, truth=run["truth"], looks=looks, score=score, picks=PICKS, race=race_score(), frame=[f["i"] for f in F[:B["dive"]]], tile=[*GRID, *TILE, *GAP],
                   rule0=json.load(open(f"{DATA}/rule0.json")),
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
