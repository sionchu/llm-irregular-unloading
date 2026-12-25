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
put(B["sweep"] + 0.12, sweep, 0.5)
for k, t in enumerate((0.02, 0.62)):  # "That's one. That's one."
    put(B["tag"] + t, pop, 0.22, rate=1.0 + 0.12 * k)
put(B["tag"] + 1.95, pop, 0.4, rate=0.85)
put(B["try41"] + 1.02, key, 0.25)
put(B["real41"] + 0.2, tick, 0.35)
H = hits(B["real41"], B["again"])
print("hits", [(round(t, 2), round(v, 1)) for t, v, _ in H])
last = -1
for t, v, x in H:
    if t - last > 0.07:
        put(t, thud, 0.3 * v ** 0.8, pan=float(np.clip(x, -0.5, 0.5)), rate=0.9 + 0.08 * (len(H) and (H.index((t, v, x)) % 4)))
        last = t
for k in range(1, 6):
    put(B[f"look{k}"] + 0.05, key, 0.36, rate=1 + 0.06 * k)
put(B["try56pull"] + 1.5, soft, 0.8)
put(B["try11pull"] + 0.8, pop, 0.22)
score = [s[0] for s in film["score"]]
for t in range(5, 48):  # every box that leaves the wall
    if score[t] > (score[t - 1] if t else 0) and (f"turn{t}" in B or t == 5):
        a = B["real11"] if t == 5 else B[f"turn{t}"]
        b = min((v for v in B.values() if v > a + 1e-6), default=a + 0.3)
        put(a + 0.62 * (b - a), [tick, key][t % 2], 0.42, pan=0.25, rate=[1.0, 1.1, 0.94][t % 3])
for t, v, x in [h for h in hits(B["fast"], B["hand"]) if h[1] > 2.5][:4]:
    put(t, thud, 0.5)
put(B["hand"] + 0.12, pop, 0.3)
put(B["end"] + 3.22, pop, 0.4, rate=0.85)
put(B["end"] + 5.12, pop, 0.25)
put(B["end"] + 10.75, soft, 0.8)
peak = np.abs(mix).max()
print("peak", round(float(peak), 2))
mix = np.tanh(mix / max(1.0, peak * 0.8)) * 0.85
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-b:a", "192k", f"{HERE}/sound.mp3"], input=mix.astype("f4").tobytes(), check=True)
