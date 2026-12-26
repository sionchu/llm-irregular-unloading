"""The opening: ten walls (five walls, two deciders) emptied in the same 7.5 s.
  python race.py shots <folder>   rec\\shots_race_<rule|opus><seed>.json, one tile each, for sim\\u1_playback.py
  python race.py grid <folder>    the ten tiles -> assets\\race.mp4: forwards, a hold, back to the start, a hold (beats of film.py)"""
import json
import os
import subprocess
import sys

import numpy as np

import film
from shots import REC, spec

NAME = dict(rule="rule", opus="see")  # recordings: video\rec\<name><seed>_cell.npz
BLEND, RES = 4, (504, 776)  # poses averaged into one frame, px of a tile (twice its size in the film)


def rows(rec):
    """Pose of every frame, and the result of every step. Each step of the run (one grasp or one hand-off) takes the same time, as in film.race_score."""
    d, t = np.load(rec), film.Tape.__new__(film.Tape)
    t.box, t.arm, t.ev = d["boxes"][::2], d["arm"][::2], json.load(open(rec[:-4] + "_events.json"))
    P, n = t.picks(), len(t.box)
    seg = [(p["f0"], p["f0"] + 24) if p["result"] == "handoff" else (max(p["f0"], p["grip"] - 12), p.get("rel", p["f1"]) + 20) for p in P]
    seg[0] = (P[0]["look"] - 56, seg[0][1])  # frame 0 is the first pose of the film's own clip of this wall
    x = np.arange(film.RACE * BLEND) / BLEND / (film.RACE - 1) * len(P)
    j = np.minimum(x.astype(int), len(P) - 1)
    a, b = np.array(seg, float)[j].T
    r = np.clip(a + (b - a) * np.minimum(x - j, 1), 0, n - 1).round().astype(int)
    r[:BLEND] = seg[0][0]
    return (r * 2).tolist(), [p["result"] for p in P]


def shots(out):
    e, k = film.RACE_CAM, max(film.TILE[0] / film.W, film.TILE[1] / film.H) * film.W / film.TILE[0]  # the tile is the middle of the full frame
    for key, (run, _) in film.ROWS.items():
        for seed in film.SEEDS:
            rec = f"{REC}/{NAME[key]}{seed}_cell.npz"
            if not os.path.exists(rec):
                print("no recording:", rec)
                continue
            r, n = rows(rec)
            assert n == [e["result"] for e in json.load(open(f"{film.RESULTS}/{run}_{seed}.json", encoding="utf8"))["log"]], (key, seed, n)
            spec(f"race_{key}{seed}", rec, out, [dict(name=f"{key}{seed}", rows=r, blend=BLEND, sub=2, cam=[[e[:3], e[3:6], round(e[6] * k, 3)]])])
            print(key, seed, len(n), "steps, same results as the logged run")


def grid(out):
    (w, h), (gx, gy) = film.TILE, film.GAP
    film.build()
    B, fps = {k: v / film.FPS for k, v in film.B.items()}, film.FPS
    names = [f"{out}/{key}{seed}.mp4" for key in film.ROWS for seed in film.SEEDS]
    f = [f"[{i}]scale={w}:{h}:flags=area[t{i}]" for i in range(10)]
    f += ["".join(f"[t{i}]" for i in range(10)) + "xstack=inputs=10:fill=0x14110d:layout=" + "|".join(f"{i % 5 * (w + gx)}_{i // 5 * (h + gy)}" for i in range(10)) + ",split[a][b]"]
    back, hold = B["dive"] - B["rewind"], B["in"] - B["dive"]
    f += [f"[a]tpad=stop_mode=clone:stop_duration={B['rewind'] - B['result']}[f]", f"[b]reverse,setpts=PTS*{back * fps / film.RACE},fps={fps},tpad=stop_mode=clone:stop_duration={hold + 0.2}[r]",
          f"[f][r]concat,trim=end_frame={film.B['in'] - film.B['race']}[o]"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *[x for n in names for x in ("-i", n)], "-filter_complex", ";".join(f), "-map", "[o]", "-r", str(fps),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", f"{film.OUT}/race.mp4"], check=True)
    print("race.mp4")


if __name__ == "__main__":
    dict(shots=shots, grid=grid)[sys.argv[1]](sys.argv[2])
