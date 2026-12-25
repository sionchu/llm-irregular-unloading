"""RGB-D camera models for the runs that see the wall only through a camera (U1_SEE=deepgl | d455 in u1_sim_cl.py).
The renderer gives an exact depth image; observe() turns it into what the real sensor would return: scale error, noise that grows
with distance squared, the shadow of the second lens, lost pixels at depth steps and at grazing angles.

  deepgl  Mech-Eye DEEP-GL (structured light, 1.2-3.5 m): 3 mm accuracy at 3 m, 1 mm repeatability (ABB product page);
          image, field of view, noise constant, baseline and matching window as in UnloadBench (arXiv 2612.02100), Table S2.
  d455    RealSense D455 (active stereo, 0.6-6 m): under 2 % error at 4 m, 87 x 58 deg, 95 mm baseline (Intel product page);
          noise constant from 0.08 px subpixel error at 1280 x 720. Taken as 1 % scale error (one sigma), our reading of "under 2 %"."""
import numpy as np

SENSORS = {
    "deepgl": dict(res=(1200, 1000), hfov=53.1, k=1.11e-4, scale=0.001, base=0.30, win=0.2, near=1.2, far=4.2),
    "d455": dict(res=(1280, 720), hfov=87.0, k=1.25e-3, scale=0.01, base=0.095, win=0.65, near=0.6, far=6.0),
}
# mast at the left of the robot, base at its rear stop; the arm swings to the right before every image
EYE, TGT = np.array([-0.8, -3.1, 2.05]), np.array([0.02, 0.0, 1.27])


def intrinsics(name):
    w, h = SENSORS[name]["res"]
    f = w / 2 / np.tan(np.radians(SENSORS[name]["hfov"]) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def look_at(eye, tgt):
    """Camera pose, x right, y down, z forward (OpenCV), camera -> world."""
    z = (tgt - eye) / np.linalg.norm(tgt - eye)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


def cloud(D, K, T):
    """Depth image -> world points (h, w, 3), NaN where the camera returned nothing."""
    h, w = D.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    P = np.stack([(u - K[0, 2]) / K[0, 0] * D, (v - K[1, 2]) / K[1, 1] * D, D], -1)
    return P @ T[:3, :3].T + T[:3, 3]


def _smooth(a, s):
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(a, s)


def observe(Z, name, rng, bias):
    """Exact depth image Z (m) -> sensor depth, NaN = no return. bias = this camera's scale error, drawn once per run."""
    from scipy.ndimage import maximum_filter, minimum_filter

    s, K = SENSORS[name], intrinsics(name)
    f, (h, w) = K[0, 0], Z.shape
    win = max(1.0, f * np.radians(s["win"]))  # matching window in px
    bad = ~np.isfinite(Z) | (Z < s["near"]) | (Z > s["far"])
    Z = np.where(bad, 50.0, Z)
    # shadow: a nearer surface covers this point from the second lens, one baseline to the right
    d = f * s["base"] / Z
    row = np.repeat(np.arange(h)[:, None], w, 1)
    c = np.round(np.arange(w)[None] - d).astype(int)
    ok = c >= 0
    front = np.zeros((h, w))
    np.maximum.at(front, (row[ok], c[ok]), d[ok])
    lost = np.zeros((h, w), bool)
    lost[ok] = front[row[ok], c[ok]] > d[ok] * 1.01 + 0.5
    n = int(round(win)) | 1
    step = maximum_filter(Z, n) - minimum_filter(Z, n)
    lost |= (step > 0.02 + 0.02 * Z) & (rng.random(Z.shape) < 0.7)
    gx, gy = np.gradient(Z, axis=1) * f / Z, np.gradient(Z, axis=0) * f / Z
    lost |= np.hypot(gx, gy) > np.tan(np.radians(80))
    lost |= rng.random(Z.shape) < 0.005
    e = _smooth(rng.normal(size=Z.shape), win / 2)
    e /= e.std()
    D = Z * (1 + bias) + s["k"] * Z ** 2 * e
    D[bad | lost] = np.nan
    return D.astype("f4")
