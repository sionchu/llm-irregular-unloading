"""Camera-only runs are two programs (run.ps1 -See <sensor>), so that no true box position can reach the decisions:
  cell : u1_sim_cl.py --agent cell. The "real" container. Takes the camera image, runs the joint trajectories it is sent, reports
         only what a real cell reports (joints, vacuum held or not), and counts falls for the score.
  twin : u1_sim_cl.py --agent ikrule | ruleprev | opus with U1_ROLE=twin. Never opens the wall file. Rebuilds its own wall from every
         camera image (u1_see.py) and checks, previews and decides on that.
This file: the messages between the two, and the twin's memory of items from image to image."""
import json
import os
import time

import numpy as np


# ---- messages: cmd_NNNN.json -> rep_NNNN.json in one folder ----
def _put(path, o):
    json.dump(o, open(path + ".tmp", "w"), default=lambda a: a.tolist())
    os.replace(path + ".tmp", path)


def _get(path, max_s):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > max_s:
            raise SystemExit(f"[u1] no answer: {path}")
        time.sleep(0.02)
    t0 = time.time()
    while True:  # Windows: a file that was renamed a moment ago can still be locked
        try:
            return json.load(open(path))
        except PermissionError:
            if time.time() - t0 > 10:
                raise
            time.sleep(0.05)


class Link:
    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.dir, self.n = folder, 0

    def ask(self, cmd, **kw):
        """twin -> cell, waits for the answer"""
        _put(os.path.join(self.dir, f"cmd_{self.n:04d}.json"), dict(cmd=cmd, **kw))
        r = _get(os.path.join(self.dir, f"rep_{self.n:04d}.json"), 900)
        self.n += 1
        return r

    def wait(self):
        """cell: next command. The twin can think for hours (LLM quota); run.ps1 stops the cell if the twin ends."""
        return _get(os.path.join(self.dir, f"cmd_{self.n:04d}.json"), 12 * 3600)

    def reply(self, **kw):
        _put(os.path.join(self.dir, f"rep_{self.n:04d}.json"), kw)
        self.n += 1


class Tape(Link):
    """One side of a finished run again, without the other (U1_TAPE = its folder): the messages come from the files of that run.
    New files go to `folder`."""

    def __init__(self, folder, tape):
        super().__init__(folder)
        self.tape = tape

    def ask(self, cmd, **kw):
        self.n += 1
        return _get(os.path.join(self.tape, f"rep_{self.n - 1:04d}.json"), 5)

    def wait(self):
        return _get(os.path.join(self.tape, f"cmd_{self.n:04d}.json"), 5)

    def reply(self, **kw):
        self.n += 1


def link(*sub):
    d, t = os.environ["U1_IO"], os.environ.get("U1_TAPE")
    return Tape(os.path.join(d, *sub), os.path.join(t, *sub)) if t else Link(os.path.join(d, *sub))


# ---- memory of items ----
def _inside(p, o, m=0.0):
    return np.all(np.abs((np.atleast_2d(p) - o["c"]) @ o["R"]) < o["size"] / 2 + m, axis=1)


def _grid(o, n=5):
    g = (np.arange(n) + 0.5) / n - 0.5
    return np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3) * o["size"] @ o["R"].T + o["c"]


def _half(o, v):
    """Half extent of an item along direction v."""
    e = np.abs(v @ o["R"])
    if o["kind"] == "tube":
        return e[2] * o["size"][2] / 2 + np.sqrt(max(0.0, 1 - e[2] ** 2)) * o["size"][0] / 2
    return float(e @ o["size"]) / 2


def extent(o):
    """Half extents along the container axes."""
    return np.array([_half(o, v) for v in np.eye(3)])


def loosened(O, k):
    """Items of O that lose their hold when item k is taken out: k, what rests on it or leans on it, and what rests on those in turn,
    unless its middle still lies over something that stays."""
    out = {k}
    for i in sorted(range(len(O)), key=lambda i: O[i]["c"][2]):
        if i in out:
            continue
        near = [j for j in range(len(O)) if j != i and overlap(O[i], O[j]) > -0.025]
        below = [j for j in near if O[j]["c"][2] < O[i]["c"][2] - 0.03]
        if not out.intersection(below) and not (abs(O[i]["R"][2]).max() < np.cos(np.radians(5)) and out.intersection(near)):
            continue
        X, e = O[i]["c"][0], extent(O[i])[0]
        S = [(max(X - e, O[j]["c"][0] - f), min(X + e, O[j]["c"][0] + f)) for j in below if j not in out for f in [extent(O[j])[0]]]
        if not S or not min(a for a, _ in S) <= X <= max(b for _, b in S):
            out.add(i)
    return out


RING = np.stack([f(np.radians(np.arange(0, 180, 15))) for f in (np.cos, np.sin)], 1)


def overlap(a, b):
    """How deep two items are inside each other (m, <= 0: apart). Separating axes; the round side of a tube counts every 15 degrees."""
    d = a["c"] - b["c"]
    V = [a["R"].T, b["R"].T, np.cross(a["R"].T[:, None], b["R"].T[None]).reshape(-1, 3)] + [RING @ o["R"][:, :2].T for o in (a, b) if o["kind"] == "tube"]
    V = np.concatenate(V)
    n = np.linalg.norm(V, axis=1)
    V = V[n > 1e-3] / n[n > 1e-3, None]
    h = 0.0
    for o in (a, b):
        e = np.abs(V @ o["R"])
        h = h + (e[:, 2] * o["size"][2] / 2 + np.sqrt(np.maximum(0.0, 1 - e[:, 2] ** 2)) * o["size"][0] / 2 if o["kind"] == "tube" else e @ o["size"] / 2)
    return float((h - np.abs(V @ d)).min())


def untangle(items, tol=0.004):
    """The guessed reach behind a face can run into its neighbours. Shorten the guess, starting with the item that is in the way most."""
    near = {i: [j for j, b in enumerate(items) if j != i and np.linalg.norm(b["c"] - a["c"]) < (np.linalg.norm(b["size"]) + np.linalg.norm(a["size"])) / 2]
            for i, a in enumerate(items)}
    clash = lambda q, i: sum(max(0.0, overlap(q, items[j]) - tol) for j in near[i])
    todo = {i for i, o in enumerate(items) if not o["measured"]}
    while todo:
        w, i = max((clash(items[i], i), i) for i in todo)
        if w <= 0:
            break
        todo.remove(i)
        o, best = items[i], (w, None)
        L0 = o["size"][o["deep"]]
        for L in np.arange(L0 - 0.03, max(o["seen"], 0.10) - 0.001, -0.03):
            q = dict(o, size=o["size"].copy(), c=o["c"] + o["out"] * (L0 - L) / 2)
            q["size"][o["deep"]] = L
            v = clash(q, i)
            if v < best[0] - 0.002:
                best = (v, q)
            if v <= 0:
                break
        if best[1]:
            o.update(size=best[1]["size"], c=best[1]["c"])
    return items


class Memory:
    """Gives every item a number that it keeps from image to image, and keeps items that the camera cannot see for a while."""

    def __init__(self):
        self.items, self.next = [], 1

    def update(self, seen, D, K, T):
        """seen = items of u1_see.look on this image (D, K, T) -> all items believed to be in the container"""
        old, pairs = self.items, []
        for i, o in enumerate(old):
            for j, s in enumerate(seen):
                d = min(np.linalg.norm(o["c"] - s["c"]), np.linalg.norm(o["face"] - s["face"]))
                if d < 0.15 and (o["kind"] == "tube") == (s["kind"] == "tube"):
                    pairs.append((d + 0.3 * np.abs(np.sort(o["size"]) - np.sort(s["size"])).max(), i, j))
        used_o, used_s = set(), set()
        for d, i, j in sorted(pairs):
            if i not in used_o and j not in used_s:
                used_o.add(i)
                used_s.add(j)
                seen[j]["id"] = old[i]["id"]
        for s in seen:
            if "id" not in s:
                s["id"], self.next = self.next, self.next + 1
            s["age"] = 0
        kept = []
        for i, o in enumerate(old):
            if i in used_o or self._gone(o, D, K, T):
                continue
            G = _grid(o)
            if max([_inside(G, s).mean() for s in seen] + [0.0]) > 0.3 or any(_inside(s["c"], o)[0] for s in seen):
                continue  # something else is seen in its place now
            kept.append(dict(o, age=o["age"] + 1))
        self.items = untangle(seen + kept)
        return self.items

    def _gone(self, o, D, K, T):
        """The camera looks through the place where the item was."""
        Ti = np.linalg.inv(T)
        P = o["pts"] @ Ti[:3, :3].T + Ti[:3, 3]
        u, v = (K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2]).astype(int), (K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]).astype(int)
        ok = (u >= 0) & (u < D.shape[1]) & (v >= 0) & (v < D.shape[0])
        z = D[v[ok], u[ok]]
        return bool(np.mean(z > P[ok, 2] + 0.05) > 0.3) if ok.any() else True

    def drop(self, i):
        self.items = [o for o in self.items if o["id"] != i]
