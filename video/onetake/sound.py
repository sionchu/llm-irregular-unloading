"""Sounds of the film, each with a cause on screen: python sound.py <folder with the HyperFrames effects> -> sound.mp3.
Run after film.py. The effects are HyperFrames' own (skills/media-use/audio/assets/sfx, Pixabay Content License); the mix is kept in the repo."""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR, SFX = 48000, sys.argv[1]
film = json.load(open(f"{HERE}/assets/film.json"))
B = {k: v / film["fps"] for k, v in film["beats"].items()}
mix = np.zeros((int(film["n"] / film["fps"] * SR), 2), "f4")


def load(name, low=0):
    """mono, first transient at 0, peak 1; low = low pass in Hz (a sound that is only in the head)"""
    f = ["-af", f"lowpass=f={low}:p=2,lowpass=f={low}:p=2"] if low else []
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f"{SFX}/{name}.mp3", *f, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, "f4")
    x = x / np.abs(x).max()
    return x[max(0, int(np.argmax(np.abs(x) > 0.35)) - 60):]


def put(t, x, vol, pan=0.0, rate=1.0):
    """light arrives first: one frame after its picture"""
    if rate != 1.0:
        x = np.interp(np.arange(0, len(x) - 1, rate), np.arange(len(x)), x)
    a = int((t + 1 / film["fps"]) * SR)
    x = x[:len(mix) - a] * vol
    mix[a:a + len(x), 0] += x * min(1, 1 - pan)
    mix[a:a + len(x), 1] += x * min(1, 1 + pan)


def hits(a, b):
    """(film time, speed, x) of every box that lands between two film times of a stretch of the real wall"""
    fps, M = film["fps"], film["slots"]
    p = np.fromfile(f"{HERE}/assets/pose.bin", "<i2").reshape(-1, M, 7)[int(a * fps):int(b * fps), :, :3] / film.get("scale", 1000.0)
    v = np.diff(p[:, :, 2], axis=0) * fps
    out = []
    for j in range(M):
        for k in range(1, len(v)):
            if v[k - 1, j] < -1.2 and v[k, j] > 0.35 * v[k - 1, j]:
                out.append((a + (k + 1) / fps, -v[k - 1, j], p[k, j, 0]))
    return sorted(out)


def short(x, tau):
    """the long bass note becomes a knock"""
    return x * np.exp(-np.arange(len(x)) / SR / tau)


thud, soft = short(load("impact-bass-1"), 0.07), short(load("impact-bass-1", 220), 0.16)
tick, pop, key = load("click-soft"), load("pop"), load("key-press")
sweep = load("whoosh-short")
# the written program: suction on every grip, a carton fewer; then the load changes and the pad closes on air
beat = film["plan"]["beat"] / film["fps"]
for k in range(4):
    put(B["why"] + (k + 0.4) * beat, key, 0.34, rate=0.95 + 0.04 * k)
put(B["mess"] + 0.05, sweep, 0.55, rate=0.75)
for k in range(7):
    put(B["mess"] + 0.45 + 0.09 * k + 0.02 * (k % 3), short(thud, 0.03), 0.16 + 0.03 * (k % 2), pan=0.3 * (-1) ** k, rate=1.2 + 0.1 * (k % 4))
for k in range(2):
    put(B["miss"] + (k + 0.4) * beat, soft, 0.6)
put(B["person"] + 0.05, pop, 0.35, rate=0.85)
# ten walls: a tick for every tenth box out of the ten walls, a knock when one step drops five or more
R = np.array(film["race"])  # row, wall, frame, (out, fell, person)
tens = R[..., 0].sum((0, 1)) // 10
for k in np.flatnonzero(np.diff(tens) > 0) + 1:
    put(B["race"] + k / film["fps"], [tick, key][k % 2], 0.2, rate=0.9 + 0.35 * k / len(tens))
last = -1
for r, w, k in sorted(np.argwhere(np.diff(R[..., 1]) >= 5).tolist(), key=lambda x: x[2]):
    if (k + 1) / film["fps"] - last > 0.1:
        last = (k + 1) / film["fps"]
        put(B["race"] + last, thud, 0.03 * min(12, int(R[r, w, k + 1, 1] - R[r, w, k, 1])) + 0.1, pan=(w - 2) * 0.2)
put(B["result"] + 0.12, pop, 0.4, rate=0.85)
for k in range(10):  # back to the start
    put(B["rewind"] + 0.085 * k, tick, 0.16, rate=1.3 - 0.05 * k)
put(B["dive"], sweep, 0.45, rate=0.8)
put(B["sweep"] + 0.12, sweep, 0.5)
for k, t in enumerate((0.02, 0.62)):  # "That's one. That's one."
    put(B["tag"] + t, pop, 0.22, rate=1.0 + 0.12 * k)
put(B["tag"] + 1.95, pop, 0.4, rate=0.85)
for k in range(len(film["rule0"])):  # the rule goes down its list (times as in film.js)
    put(B["rule0"] + 0.45 + (0 if k == 0 else 1.0 + 0.25 * (k - 1)), key if k < len(film["rule0"]) - 1 else pop, 0.3, rate=1.1 - 0.03 * k)
put(B["mine41"], pop, 0.3)
put(B["try41"] + 0.72, key, 0.25)
put(B["real41"] + 0.2, tick, 0.35)
put(B["rule13"] + 0.05, tick, 0.35)
H = hits(B["real41"], B["rule13"]) + hits(B["rule13"], B["again"])
print("hits", [(round(t, 2), round(v, 1)) for t, v, _ in H])
last = -1
for t, v, x in H:
    if t - last > 0.07:
        put(t, thud, 0.3 * v ** 0.8, pan=float(np.clip(x, -0.5, 0.5)), rate=0.9 + 0.08 * (len(H) and (H.index((t, v, x)) % 4)))
        last = t
for k in range(1, 6):
    put(B[f"look{k}"] + 0.05, key, 0.36, rate=1 + 0.06 * k)
put(B["try56pull"] + 1.5, soft, 0.8)
put(B["try21"], pop, 0.22, rate=0.9)
put(B["try21"] + 0.57, soft, 0.45)
put(B["try11pull"] + 0.8, pop, 0.22)
score = [s[0] for s in film["score"]]
for t in [t for t in range(5, 48) if t != 38]:  # every box that leaves the wall
    if score[t] > (score[t - 1] if t else 0) and (f"turn{t}" in B or t == 5):
        a = B["real11"] if t == 5 else B[f"turn{t}"]
        b = min((v for v in B.values() if v > a + 1e-6), default=a + 0.3)
        put(a + 0.62 * (b - a), [tick, key][t % 2], 0.42, pan=0.25, rate=[1.0, 1.1, 0.94][t % 3])
for key_, start in (("rule", "five"), ("opus", "seven")):  # the tube: one place for the pad after the other
    a = film["pair"][key_]
    for k in range(len(a["aims"])):
        put(B[start] + (3 + k * a["every"]) / film["fps"], tick, 0.4, pan=-0.4 if key_ == "rule" else 0.4, rate=1.0 if key_ == "rule" else 1.0 + 0.05 * k)
put(B["left"] + 0.05, soft, 0.6, pan=-0.4)
put(B["yes"] + 0.05, pop, 0.4, pan=0.4)
put(B["sum"] + 0.05, pop, 0.35, rate=0.85)
for t, v, x in [h for h in hits(B["fast"], B["tube"]) + hits(B["turn39"], B["hand"]) if h[1] > 2.5][:4]:
    put(t, thud, 0.5)
put(B["hand"] + 0.12, pop, 0.3)
put(B["end"] + 3.22, pop, 0.4, rate=0.85)
put(B["end"] + 5.12, pop, 0.25)
for k in range(3):  # the three lines of the last picture
    put(B["end"] + 10.9 + 0.75 * k, [tick, key, pop][k], 0.35)
put(B["end"] + 12.55, soft, 0.6)
peak = np.abs(mix).max()
print("peak", round(float(peak), 2))
mix = np.tanh(mix / max(1.0, peak * 0.8)) * 0.85
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-b:a", "192k", f"{HERE}/sound.mp3"], input=mix.astype("f4").tobytes(), check=True)
