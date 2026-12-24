"""Find the items of the wall in one RGB-D image: SAM 2.1 splits the photo into pieces, the depth points of every piece give the
position, tilt and size of a box or tube. Nothing here reads the simulator state.

    python u1_see.py show <tNNN.npz> [out.jpg]        what it finds in one image
    python u1_see.py score <dir> [dir ...]            against the truth files of run.ps1 -Dump
    python u1_see.py serve <folder>                   answers the twin of a camera-only run (u1_cell.py); its own program because
                                                      Isaac Sim's Python cannot load transformers next to its own torch
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u1_rgbd

MODEL = "facebook/sam2.1-hiera-large"
WALL_X, ROOF_Z, BACK_Y = 1.15, 2.69, 0.67  # empty container, known to the robot


def cargo(P, sensor):
    """Pixels that belong to the load: inside the container (or fallen out just in front of it), off its walls by more than the noise."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    m = 3 * u1_rgbd.SENSORS[sensor]["k"] * 3.5 ** 2
    with np.errstate(invalid="ignore"):
        return (np.abs(x) < WALL_X - max(0.02, m)) & (z > max(0.025, m)) & (z < ROOF_Z - max(0.03, m)) & (y < BACK_Y - max(0.03, m)) & (y > -1.2)


def rescale(D, K, T):
    """Factor that undoes the scale error of the depth camera: the one that puts most points on the floor, side walls and back of the
    container, whose places are known. Within 0.3 % of 1 it stays 1."""
    P = u1_rgbd.cloud(D, K, T)[::6, ::6].reshape(-1, 3)
    P = P[np.isfinite(P[:, 0])] - T[:3, 3]
    S, n = np.arange(0.96, 1.0401, 0.0025), []
    for s in S:
        x, y, z = (P * s + T[:3, 3]).T
        ok = (np.abs(x) < WALL_X + 0.1) & (y > -0.5) & (y < BACK_Y + 0.1) & (z > -0.1)
        d = np.min([np.abs(np.abs(x) - WALL_X), np.abs(y - BACK_Y), np.abs(z)], 0)[ok]
        n.append(np.exp(-(d / 0.012) ** 2).sum())
    s = float(S[int(np.argmax(n))])
    return 1.0 if abs(s - 1) < 0.003 else s


class Sam:
    def __init__(self, model=MODEL):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.t, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.m = Sam2Model.from_pretrained(model, dtype=torch.float16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()
        self.p = Sam2Processor.from_pretrained(model)

    def masks(self, img, pts, size, batch=64):
        """Three nested masks per prompt point, at `size` (h, w) -> masks (n, h, w) bool, predicted IoU, stability."""
        t = self.t
        with t.inference_mode():
            x = self.p(images=img, return_tensors="pt").to(self.dev)
            emb = self.m.get_image_embeddings(x["pixel_values"].to(self.m.dtype))
            M, S, B = [], [], []
            for i in range(0, len(pts), batch):
                q = pts[i:i + batch]
                y = self.p(input_points=[[[p] for p in q.tolist()]], input_labels=[[[1]] * len(q)],
                           original_sizes=x["original_sizes"], return_tensors="pt").to(self.dev)
                o = self.m(input_points=y["input_points"].to(self.m.dtype), input_labels=y["input_labels"], image_embeddings=emb, multimask_output=True)
                lo = t.nn.functional.interpolate(o.pred_masks[0].float(), size=size, mode="bilinear", align_corners=False)
                a, b = (lo > 1).sum((-1, -2)), (lo > -1).sum((-1, -2)).clamp(min=1)
                M.append((lo > 0).flatten(0, 1).cpu().numpy())
                S.append(o.iou_scores[0].flatten().float().cpu().numpy())
                B.append((a / b).flatten().cpu().numpy())
            del emb, o, lo
        t.cuda.empty_cache()  # Isaac Sim shares this GPU
        return np.concatenate(M), np.concatenate(S), np.concatenate(B)


# ---- one piece of the photo -> one box or tube ----
def _unit(v):
    return v / np.linalg.norm(v)


def _plane(X, tol, rng, n=150):
    """RANSAC plane, refined on its inliers -> normal, offset, inlier mask."""
    i = rng.integers(0, len(X), (n, 3))
    a, b, c = X[i[:, 0]], X[i[:, 1]], X[i[:, 2]]
    N = np.cross(b - a, c - a)
    L = np.linalg.norm(N, axis=1)
    ok = L > 1e-6
    N, a = N[ok] / L[ok, None], a[ok]
    k = np.argmax((np.abs(X @ N.T - np.sum(N * a, 1)) < tol).sum(0))
    v, d = N[k], N[k] @ a[k]
    for t in (tol, tol, tol):
        m = np.abs(X @ v - d) < t
        if m.sum() < 10:
            break
        c = X[m].mean(0)
        v = np.linalg.svd(X[m] - c, full_matrices=False)[2][2]
        d = v @ c
    return v, d, np.abs(X @ v - d) < tol


def _rect(Q):
    """Smallest rectangle around 2-D points -> axis angle in [-45, 45) deg."""
    import cv2

    return (np.radians(cv2.minAreaRect(Q.astype("f4"))[2]) + np.pi / 4) % (np.pi / 2) - np.pi / 4


def _span(q, lo=0.5):
    a, b = np.percentile(q, [lo, 100 - lo])
    return a, b


def _tube(X, axes, tol, rng):
    """Best tube around one of the given axis directions -> (cover, axis, centre line point, radius, side mask), or None."""
    best = None
    for a in axes:
        u = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.8 else [0, 1.0, 0]))
        Q = np.stack([X @ u, X @ np.cross(a, u)], 1)
        i = rng.integers(0, len(X), (200, 3))
        A, B, C = Q[i[:, 0]], Q[i[:, 1]], Q[i[:, 2]]
        b, c = B - A, C - A
        D = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            bb, cc = (b ** 2).sum(1), (c ** 2).sum(1)
            ctr = A + np.stack([(c[:, 1] * bb - b[:, 1] * cc) / D, (b[:, 0] * cc - c[:, 0] * bb) / D], 1)
        r = np.linalg.norm(ctr - A, axis=1)
        ok = np.isfinite(r) & (r > 0.05) & (r < 0.25)
        if not ok.any():
            continue
        ctr, r = ctr[ok], r[ok]
        k = np.argmax((np.abs(np.linalg.norm(Q[:, None] - ctr[None], axis=2) - r) < tol).sum(0))
        c, r = ctr[k], r[k]
        for _ in range(4):  # least squares on the inliers
            m = np.abs(np.linalg.norm(Q - c, axis=1) - r) < tol
            if m.sum() < 30:
                break
            sol = np.linalg.lstsq(np.c_[2 * Q[m], np.ones(m.sum())], (Q[m] ** 2).sum(1), rcond=None)[0]
            c, r = sol[:2], np.sqrt(max(1e-6, sol[2] + sol[:2] @ sol[:2]))
        m = np.abs(np.linalg.norm(Q - c, axis=1) - r) < tol
        if 0.05 < r < 0.25 and (best is None or m.mean() > best[0]):
            best = (float(m.mean()), a, c[0] * u + c[1] * np.cross(a, u), float(r), m)
    return best


def _normals(X, k):
    from scipy.spatial import cKDTree

    S = X[:: max(1, len(X) // 400)]
    N = X[cKDTree(X).query(S, k=min(k, len(X)))[1]]
    return np.linalg.svd(N - N.mean(1, keepdims=True), full_matrices=False)[2][:, 2]


def fit(X, eye, tol, rng, rim=0.0):
    """World points of one piece -> shape, or None if they are neither one box nor one tube.
    box : n = normal of its largest face, t1, t2 = the edges of that face, face = its centre, e = its size, dep = how far the piece
          reaches behind the face (0 = only the face is visible)
    tube: axis, face = centre of the visible end nearest the camera, rad, dep = visible length
    rim = width of the outline that was cut off the piece before (m)
    cover = share of the points the shape explains, fill = share of the face that has points."""
    if len(X) < 60:
        return None
    planes, rest = [], np.ones(len(X), bool)
    for _ in range(3):
        if rest.sum() < max(40, 0.08 * len(X)):
            break
        v, d, m = _plane(X[rest], tol, rng)
        if m.sum() < max(30, 0.08 * len(X)):
            break
        if v @ (eye - X.mean(0)) < 0:
            v, d = -v, -d
        idx = np.flatnonzero(rest)[m]
        planes.append((v, d, idx))
        rest[idx] = False
    if not planes:
        return None
    n, d, idx = planes[0]
    side = [p for p in planes[1:] if abs(p[0] @ n) < 0.2]
    cover = (len(idx) + sum(len(p[2]) for p in side)) / len(X)
    F = X[idx]
    ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0])
    t1 = _unit(ref - n * (ref @ n))
    if side:  # an edge between two faces fixes the direction better than an outline
        t1 = _unit(np.cross(n, side[0][0]))
    else:
        a = _rect(np.stack([F @ t1, F @ np.cross(n, t1)], 1))
        t1 = np.cos(a) * t1 + np.sin(a) * np.cross(n, t1)
    t2 = np.cross(n, t1)
    s1, s2 = _span(F @ t1), _span(F @ t2)
    e = np.array([s1[1] - s1[0], s2[1] - s2[0]]) + 2 * rim
    if e.min() < 0.04:
        return None
    # share of the face rectangle that has points, whole and near its four corners (a round face leaves those empty)
    q = np.stack([(F @ t1 - np.mean(s1)) / e[0], (F @ t2 - np.mean(s2)) / e[1]], 1)
    g = np.maximum(10, np.round(e / 0.02)).astype(int)
    cell = np.zeros(g, bool)
    j = np.clip(((q + 0.5) * g).astype(int), 0, g - 1)
    cell[j[:, 0], j[:, 1]] = True
    yy, xx = np.meshgrid((np.arange(g[1]) + 0.5) / g[1] - 0.5, (np.arange(g[0]) + 0.5) / g[0] - 0.5)
    corner = np.hypot(xx, yy) > 0.6
    round_ = cell[corner].mean() < 0.35 and abs(e[0] - e[1]) < 0.25 * e.max() and cell[~corner].mean() > 0.7
    dep = max([0.0] + [float(d - np.percentile(X[p[2]] @ n, 1)) for p in side])
    out = dict(kind="box", face=t1 * np.mean(s1) + t2 * np.mean(s2) + n * d, n=n, t1=t1, t2=t2, e=e, dep=dep, cover=float(cover), fill=float(cell.mean()))
    if round_ or cover < 0.85 or e.min() < 0.25:  # a narrow strip of a tube passes for a plane
        N = _normals(X, 40)
        ev = np.linalg.svd(N, full_matrices=False)[2][2]
        tb = _tube(X, [ev] + ([n] if round_ else [t1, t2]) + ([np.array([0, 0, 1.0])] if abs(ev[2]) > 0.9 else []), tol, rng)
        if tb:
            cov, a, c, r, m = tb
            r *= 1.06  # the renderer draws a round side as a few flat strips, which lie inside the true circle
            cap = np.zeros(len(X), bool)
            if abs(a @ n) > 0.97:
                cap[idx] = True
                r = max(r, float(e.mean() / 2))  # its end is in view: the outline is wider than what the side points fit
            cov = float((m | cap).mean())
            if a @ (eye - X.mean(0)) < 0:
                a = -a
            s = _span(X[m] @ a)
            s = (s[0] - rim, s[1] + rim)
            top = d * np.sign(a @ n) if cap.any() else s[1]
            u = X[m] - c
            curved = m.mean() > cover - 0.05 and np.std(np.linalg.norm(u - np.outer(u @ a, a), axis=1)) < 0.65 * np.std(F @ n)
            if curved or cov > (0.7 if round_ else max(cover + 0.05, 0.8)) and (m.mean() > 0.1 or round_):
                return dict(kind="tube", axis=a, face=c + a * top, rad=r, dep=float(top - s[0]) if m.mean() > 0.1 else 0.0, cover=cov, fill=1.0)
        if round_:  # only the end of a tube is visible
            return dict(kind="tube", axis=n, face=out["face"], rad=float(e.mean() / 2), dep=0.0, cover=float(cover), fill=1.0)
    return out


# ---- the whole image -> items ----
HIDDEN = 0.45  # m, assumed reach behind a face whose far end is not visible (value UnloadBench's pick executor assumes)
DENSITY = 120.0  # kg/m3, assumed for every item: a camera cannot weigh


def pieces(rgb, D, sensor, sam, grid=20):
    """-> candidate masks at half resolution (n, h/2, w/2), score, level (0 = part, 1 = in between, 2 = whole, as SAM orders them)"""
    K, T = u1_rgbd.intrinsics(sensor), u1_rgbd.look_at(u1_rgbd.EYE, u1_rgbd.TGT)
    C = cargo(u1_rgbd.cloud(D, K, T), sensor)
    h, w = D.shape
    yy, xx = np.mgrid[grid // 2:h:grid, grid // 2:w:grid]
    ok = C[yy, xx]
    none = np.zeros((0, h // 2, w // 2), bool), np.zeros(0), np.zeros(0, int)
    if not ok.any():
        return none
    M, s, b = sam.masks(rgb, np.stack([xx[ok], yy[ok]], 1), (h // 2, w // 2))
    lv = np.arange(len(s)) % 3
    area, inside = M.sum((1, 2)), (M & C[::2, ::2]).sum((1, 2))
    good = np.flatnonzero((s > 0.6) & (b > 0.8) & (area > 120) & (inside > 0.6 * area))
    if not len(good):
        return none
    good = good[np.lexsort((-(s * b)[good], -lv[good]))]
    F = M[good][:, ::2, ::2].reshape(len(good), -1).astype("f4")
    both, a = F @ F.T, F.sum(1)
    near = both > 0.85 * (a[:, None] + a[None] - both)
    keep = []
    for i in range(len(good)):  # drop near copies, whole items first
        if not near[i, keep].any():
            keep.append(i)
    keep = good[keep]
    return M[keep], (s * b)[keep], lv[keep]


def _erode(m):
    import cv2

    return cv2.erode(m.astype("u1"), np.ones((3, 3), "u1")).astype(bool)


def choose(M, sc, lv, P, C, tol, rng, rim=0.0):
    """Fit a shape to every piece and keep a set that does not overlap. A piece that is exactly made of two or more other whole
    pieces is a group of items, not an item."""
    fits = []
    for m in M:
        X = P[_erode(m) & C]
        fits.append(fit(X[rng.choice(len(X), 2500, replace=False)] if len(X) > 2500 else X, u1_rgbd.EYE, tol, rng, rim))
    area = M.sum((1, 2)).astype(float)
    F = M.reshape(len(M), -1)
    both = (F.astype("f4") @ F.T.astype("f4"))
    q = np.array([-1.0 if f is None else sc[i] * f["cover"] * (0.5 + 0.5 * min(1.0, f["fill"])) + 0.15 * lv[i] for i, f in enumerate(fits)])
    for i in range(len(M)):
        parts = [j for j in range(len(M)) if j != i and lv[j] == 2 and q[j] > 0.8 and both[i, j] > 0.85 * area[j] and area[j] < 0.85 * area[i]]
        parts = [j for j in parts if not any(k != j and both[k, j] > 0.8 * area[j] and area[k] > area[j] for k in parts)]
        if len(parts) >= 2 and area[parts].sum() > 0.8 * area[i]:
            q[i] = min(q[i], 0.3)
    for i in np.flatnonzero(lv < 2):  # tape or one side of an item: its turn comes only if the whole item was refused
        q[i] = min([q[i]] + [q[j] - 0.01 for j in range(len(M)) if lv[j] == 2 and q[j] > 0.6 and both[i, j] > 0.85 * area[i] and area[j] > 1.2 * area[i]])
    taken, out = np.zeros(F.shape[1], bool), []
    for i in np.argsort(-q):
        if q[i] < 0.45:
            break
        free = F[i] & ~taken
        if free.sum() < 0.8 * area[i]:
            continue
        taken |= F[i]
        out.append((int(i), fits[i], float(q[i])))
    return out


def _split(m, f, M, lv, P, C):
    """SAM can take two cartons of one width, stacked, for one. Each carton has one strip of tape down its face, so two strips of tape
    end to end are two cartons. -> masks"""
    if f["kind"] != "box":
        return [m]
    X, best = P[m & C], [m]
    for a, b, ea, eb in ((f["t2"], f["t1"], f["e"][1], f["e"][0]), (f["t1"], f["t2"], f["e"][0], f["e"][1])):
        S = []
        for i in np.flatnonzero(lv == 0):
            n = M[i].sum()
            if n > 0.4 * m.sum() or (M[i] & m).sum() < 0.85 * n:
                continue
            Y = P[M[i] & C]
            if len(Y) < 30:
                continue
            u, v = _span(Y @ a), _span(Y @ b)
            if v[1] - v[0] < 0.10 and v[1] - v[0] < 0.4 * eb and u[1] - u[0] > 0.05 and not any(min(u[1], w[1]) - max(u[0], w[0]) > 0.02 for w in S):
                S.append(u)
        S.sort()
        if len(S) >= 2 and sum(u[1] - u[0] for u in S) > 0.75 * ea:
            cut = [(p[1] + q[0]) / 2 for p, q in zip(S[:-1], S[1:])]
            k = np.full(C.shape, -1)
            k[m & C] = np.searchsorted(cut, X @ a)
            best = [k == i for i in range(len(S))]
            break
    return best


def _trim(fs, ms, P, C):
    """A mask that leaks along its neighbour makes the face too long: the rectangle then covers pixels of the neighbour in the same plane.
    Pull the edges in to where own pixels outweigh the others."""
    for f, m in zip(fs, ms):
        if f["kind"] != "box":
            continue
        o = np.any([k for k in ms if k is not m], 0) & ~m if len(ms) > 1 else np.zeros(C.shape, bool)
        h = f["e"] / 2
        A, O = (np.stack([(X - f["face"]) @ f["t1"], (X - f["face"]) @ f["t2"], (X - f["face"]) @ f["n"]], 1) for X in (P[m & C], P[o & C]))
        O = O[(np.abs(O[:, 2]) < 0.02) & np.all(np.abs(O[:, :2]) < h, 1)][:, :2]
        A = A[np.abs(A[:, 2]) < 0.02][:, :2]
        if len(O) < 0.05 * len(A):
            continue
        b = np.array([-h, h])
        gain = lambda b: np.all((A > b[0]) & (A < b[1]), 1).sum() - 2 * np.all((O > b[0]) & (O < b[1]), 1).sum()
        for _ in range(2):
            for a in (0, 1):
                for k in (0, 1):
                    L, S = b[1, a] - b[0, a], []
                    for c in np.arange(0, 0.6 * L, 0.01):
                        q = b.copy()
                        q[k, a] += c if k == 0 else -c
                        S.append((gain(q), -c, q))
                    b = max(S, key=lambda x: x[:2])[2]
        if (b[1] - b[0]).min() > 0.05:
            f["face"] = f["face"] + f["t1"] * b[:, 0].mean() + f["t2"] * b[:, 1].mean()
            f["e"] = b[1] - b[0]
    return fs


def _far_end(X0, step, n_try, D, K, T):
    """Follow a visible face past its last seen point: True if the camera sees something farther away there, so the face really ends."""
    Ti = np.linalg.inv(T)
    p = (np.atleast_2d(X0) + step) @ Ti[:3, :3].T + Ti[:3, 3]
    u, v = (K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]).astype(int), (K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < D.shape[1]) & (v >= 0) & (v < D.shape[0])
    if ok.sum() < max(1, len(p) // 2):
        return False
    z = D[v[ok], u[ok]]
    return bool(np.mean(z > p[ok, 2] + 0.04) > 0.5)


def _to_floor(o):
    """cargo() cuts off the lowest 2.5 cm; an upright item that ends there stands on the floor."""
    H, h = o["R"][:, 2], o["size"][2]
    z = o["c"][2] - h / 2
    if H[2] > 0.985 and 0.0 < z < 0.05:
        o["size"][2], o["c"] = h + z, o["c"] - H * z / 2
    return o


def solid(f, rgb_med, D, K, T):
    """Shape -> closed item: kind, centre c, rotation R (columns = its w, d, h axes), size (w, d, h), measured = the reach behind the
    face was seen to its end. What the camera cannot see is filled with HIDDEN: size[deep], behind the face that looks along out, of which
    `seen` metres are visible."""
    if f["kind"] == "tube":
        a, r = f["axis"], f["rad"]
        end = f["dep"] > 0.1 and _far_end(f["face"] - a * f["dep"], -a * 0.05, 1, D, K, T)
        across = abs(a @ _unit(u1_rgbd.EYE - f["face"])) < 0.6  # seen from the side: its length is what we see between its neighbours
        L = f["dep"] if end or (across and f["dep"] > 0.1) else max(f["dep"], HIDDEN)
        if a[1] < -0.5:  # lying toward the robot: it cannot reach through the back wall
            L = min(L, max(0.1, (BACK_Y - f["face"][1]) / -a[1]))
        x = _unit(np.cross([0, 1.0, 0] if abs(a[1]) < 0.8 else [0, 0, 1.0], a))
        up = a if a[2] > 0 else -a
        x = _unit(np.cross(np.cross(up, x), up))
        return _to_floor(dict(kind="tube", c=f["face"] - a * L / 2, R=np.column_stack([x, np.cross(up, x), up]), size=np.array([2 * r, 2 * r, L]), measured=end,
                              out=a, deep=2, seen=f["dep"]))
    n, dep = f["n"], f["dep"]
    ends = dep > 0.08 and _far_end(np.array([f["face"] - n * dep + f["t1"] * f["e"][0] * a + f["t2"] * f["e"][1] * b
                                             for a in (-0.45, 0, 0.45) for b in (-0.45, 0, 0.45)]), -n * 0.05, 9, D, K, T)
    L = dep if ends else max(dep, HIDDEN)
    if n[1] < -0.5:
        L = min(L, max(0.08, (BACK_Y - f["face"][1]) / -n[1]))
    if n[2] > 0.7:  # seen from above: it stands on something, at most down to the floor
        L = min(L, max(0.08, f["face"][2] / n[2]))
    A, s = [f["t1"], f["t2"], n], [f["e"][0], f["e"][1], L]
    c = f["face"] - n * L / 2
    h = int(np.argmax([abs(a[2]) for a in A]))
    d = max((i for i in range(3) if i != h), key=lambda i: abs(A[i][1]))
    w = 3 - h - d
    H = A[h] * np.sign(A[h][2])
    Y = A[d] * (np.sign(A[d][1]) or 1.0)
    R = np.column_stack([np.cross(Y, H), Y, H])
    white = rgb_med.min() > 150 and rgb_med.max() - rgb_med.min() < 25  # polybags are white, cartons brown
    return _to_floor(dict(kind="bag" if white else "box", c=c, R=R, size=np.array([s[w], s[d], s[h]]), measured=ends,
                          out=n, deep=[w, d, h].index(2), seen=dep))


def look(rgb, D, sensor, sam, rng, cand=None):
    """One RGB-D image -> list of items (centre, rotation, size, kind, mass guess) with the pixels they were seen on."""
    K, T = u1_rgbd.intrinsics(sensor), u1_rgbd.look_at(u1_rgbd.EYE, u1_rgbd.TGT)
    D = D * rescale(D, K, T)
    M, sc, lv = cand if cand is not None else pieces(rgb, D, sensor, sam)
    P = u1_rgbd.cloud(D, K, T)[1::2, 1::2]  # the middle of a mask pixel lies between two image pixels; this one fits the true edges best
    C = cargo(P, sensor)
    if not len(M):
        return [], C
    tol = max(0.004, 3 * u1_rgbd.SENSORS[sensor]["k"] * 3.2 ** 2)
    out, S = [], []
    rim = 2.6 * 3.2 / K[0, 0]  # one mask pixel cut off, and masks end a little early (measured on the development walls)
    for i, f, q in choose(M, sc, lv, P, C, tol, rng, rim):
        ms = _split(M[i], f, M, lv, P, C)
        fs = [f] if len(ms) == 1 else [fit(P[_erode(m) & C], u1_rgbd.EYE, tol, rng, rim) for m in ms]
        if any(g is None for g in fs):
            ms, fs = [M[i]], [f]
        S += [(m, g, q) for m, g in zip(ms, fs)]
    _trim([g for _, g, _ in S], [m for m, _, _ in S], P, C)
    for m, g, q in S:
        o = solid(g, np.median(rgb[::2, ::2][m], 0), D, K, T)
        o.update(mask=m, q=q, mass=float(np.clip(DENSITY * np.prod(o["size"]) * (0.785 if o["kind"] == "tube" else 1), 0.3, 25)), face=g["face"],
                 pts=(lambda X: X[rng.choice(len(X), min(200, len(X)), replace=False)])(P[m & C]))
        out.append(o)
    seen = np.any([o["mask"] for o in out], 0) if out else np.zeros(C.shape, bool)
    return out, C & ~seen


# ---- development: compare with the truth ----
def _truth(f):
    import json

    from scipy.spatial.transform import Rotation

    T = json.load(open(f))
    for t in T:
        q = t["q"]
        t["R"], t["p"], t["size"] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(), np.array(t["p"]), np.array(t["size"])
    return T


def owner(P, C, T, tol):
    """Which true item every pixel shows (0 = none)."""
    I, best = np.zeros(C.shape, int), np.full(C.shape, tol)
    X = P[C]
    for t in T:
        L = np.abs((X - t["p"]) @ t["R"])
        h = t["size"] / 2
        if t["kind"].startswith("cyl"):
            a = 2 if t["kind"] == "cyl_v" else 1
            o = [i for i in range(3) if i != a]
            dr, da = np.hypot(L[:, o[0]], L[:, o[1]]) - h[o[0]], L[:, a] - h[a]
            g = np.maximum(dr, da)
        else:
            g = (L - h).max(1)
        g = np.abs(g)
        b = best[C]
        m = g < b
        b[m] = g[m]
        best[C] = b
        i = I[C]
        i[m] = t["id"]
        I[C] = i
    return I


def _paint(rgb, out, path):
    from PIL import Image, ImageDraw

    a = rgb[::2, ::2].astype(float) * 0.5
    r = np.random.default_rng(1)
    for o in out:
        a[o["mask"]] = a[o["mask"]] * 0.5 + r.uniform(40, 255, 3) * 0.5
    im = Image.fromarray(a.astype("u1"))
    d = ImageDraw.Draw(im)
    for o in out:
        y, x = np.nonzero(o["mask"])
        w = np.round(o["size"] * 100).astype(int)
        d.text((x.mean() - 16, y.mean() - 5), f"{o['kind'][0]}{w[0]}x{w[2]}{'' if o['measured'] else '?'}", fill=(255, 255, 255))
    im.save(path, quality=88)


def main():
    import glob
    import time

    sam, rows = None, []
    for f in sorted(g for d in sys.argv[2:] for g in (glob.glob(os.path.join(d, "t[0-9]*[0-9].npz")) if os.path.isdir(d) else [d])):
        z = np.load(f)
        rgb, D, sensor = z["rgb"], z["depth"], str(z["sensor"])
        cf = f[:-4] + "_sam.npz"
        if os.path.exists(cf):  # SAM output is kept: the geometry code changes more often
            c = np.load(cf)
            cand = (np.unpackbits(c["M"], axis=-1, count=int(c["w"])).astype(bool), c["s"], c["lv"])
        else:
            sam = sam or Sam()
            cand = pieces(rgb, D, sensor, sam)
            np.savez(cf, M=np.packbits(cand[0], -1), w=cand[0].shape[-1], s=cand[1], lv=cand[2])
        t0 = time.time()
        out, left = look(rgb, D, sensor, sam, np.random.default_rng(0), cand)
        dt = time.time() - t0
        _paint(rgb, out, f[:-4] + "_see.jpg")
        T = _truth(f[:-4] + "_truth.json")
        K, V = u1_rgbd.intrinsics(sensor), u1_rgbd.look_at(u1_rgbd.EYE, u1_rgbd.TGT)
        P = u1_rgbd.cloud(D * rescale(D, K, V), K, V)[1::2, 1::2]
        C = cargo(P, sensor)
        I = owner(P, C, T, 0.02 if sensor == "deepgl" else 0.06)
        px = np.bincount(I.ravel(), minlength=max(t["id"] for t in T) + 1)
        got = {}
        for o in out:
            b = np.bincount(I[o["mask"]], minlength=len(px))
            b[0] = 0
            i = int(b.argmax())
            o["id"], o["pure"] = i, b[i] / max(1, b.sum())
            if b[i] and (i not in got or b[i] > got[i][1]):
                got[i] = (o, b[i])
        vis = [t for t in T if px[t["id"]] >= 100]
        e = []
        for t in vis:
            if t["id"] not in got:
                e.append((t["id"], t["kind"], int(px[t["id"]]), None))
                continue
            o = got[t["id"]][0]
            tube = t["kind"].startswith("cyl")
            L = (o["face"] - t["p"]) @ t["R"]  # where the measured face centre lies on the true item, item axes
            h = t["size"] / 2
            k = int(np.argmax(np.abs(L) / h))  # the face it belongs to
            lat = np.linalg.norm(np.delete(L, k))
            e.append((t["id"], t["kind"], int(px[t["id"]]), dict(kind=(o["kind"] == "tube") == tube, pure=round(o["pure"], 2), off=abs(abs(L[k]) - h[k]), lat=lat,
                      size=[round(float(v), 2) for v in o["size"]], true=[round(float(v), 2) for v in t["size"]], meas=o["measured"])))
        extra = sum(1 for o in out if got.get(o["id"], (None,))[0] is not o)
        rows.append((f, len(T), len(vis), len(out), extra, float(left.sum() / max(1, C.sum())), e))
        miss = [x[:3] for x in e if x[3] is None]
        ok = [x[3] for x in e if x[3]]
        print(f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)[:4]} items {len(T)} visible {len(vis)} found {len(ok)} extra {extra} unexplained {rows[-1][5]:.2f} "
              f"face off p50/p90 {np.percentile([x['off'] for x in ok], [50, 90]).round(3)} centre {np.percentile([x['lat'] for x in ok], [50, 90]).round(3)} {dt:.1f}s missed {miss}", flush=True)
        if sys.argv[1] == "show":
            for x in e:
                print("  ", *x)
    V, G = sum(r[2] for r in rows), [x[3] for r in rows for x in r[6] if x[3]]
    good = [g for g in G if g["off"] < 0.015 and g["lat"] < 0.05 and g["kind"]]
    print(f"TOTAL images {len(rows)} visible {V} found {len(G)} ({len(G) / V:.1%}), within 1.5 cm off the face and 5 cm along it {len(good)} ({len(good) / V:.1%}), extra {sum(r[4] for r in rows)}")


def serve(folder):
    """Every request names one image; the answer is a pickle with the items in it."""
    import pickle

    from u1_cell import Link

    link, sam = Link(folder), Sam()
    while True:
        m = link.wait()
        if m["cmd"] == "stop":
            link.reply()
            return
        z = np.load(m["obs"])
        out, left = look(z["rgb"], z["depth"], str(z["sensor"]), sam, np.random.default_rng(m["seed"]))
        f = os.path.splitext(m["obs"])[0] + "_items.pkl"
        with open(f, "wb") as h:
            pickle.dump(dict(items=out, unexplained=int(left.sum()), scale=rescale(z["depth"], u1_rgbd.intrinsics(str(z["sensor"])), u1_rgbd.look_at(u1_rgbd.EYE, u1_rgbd.TGT))), h)
        link.reply(items=f)


if __name__ == "__main__":
    serve(sys.argv[2]) if sys.argv[1] == "serve" else main()
