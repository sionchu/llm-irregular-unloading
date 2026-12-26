"""Record a run while it is simulated (U1_REC) and render it afterwards from any camera (U1_PLAY + --show).
Rendering sets the recorded poses, no physics runs, so a clip shows exactly what the recorded run did."""
import json
import os

import numpy as np


class Rec:
    """One row per 1/60 s: item poses, pad pose, arm joints, base y. Events carry the row they happened at."""

    def __init__(self, path):
        self.path, self.rows, self.ev, self.n = path, [], [], None
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def row(self, boxes, eoat, q, y):
        P, E = boxes.get_world_poses(), eoat.get_world_poses()
        self.rows.append((np.concatenate([P[0].numpy(), P[1].numpy()], 1).astype("f4"),
                          np.r_[E[0].numpy()[0], E[1].numpy()[0], q, y].astype("f4")))

    def event(self, name, **kw):
        self.ev.append(dict(f=len(self.rows), ev=name, **kw))

    def part(self, n):
        """The list of items changes here (twin, new image n): one file per image, <path>_NNN.npz."""
        if self.rows and self.n is not None:
            self.save()
        self.rows, self.ev, self.n = [], [], n

    def save(self):
        if not self.rows:
            return
        root, x = os.path.splitext(self.path)
        root += "" if self.n is None else f"_{self.n:03d}"
        np.savez_compressed(root + x, boxes=np.stack([r[0] for r in self.rows]), arm=np.stack([r[1] for r in self.rows]))
        json.dump(self.ev, open(root + "_events.json", "w"), indent=0)


def _mat(p, q_wxyz):
    from scipy.spatial.transform import Rotation

    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix(), p
    return M


def _look(eye, tgt):
    z = np.asarray(eye, float) - np.asarray(tgt, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, eye
    return M


def play(st, app, items, SHOW, leds, led_mats, res):
    """Render the shots listed in the U1_PLAY json: {"rec": npz, "out": dir, "shots": [{"name", "rows": [..], "blend": n (average n
    rows into one frame, for time lapses), "cam": [[eye xyz, target xyz, focal], ..] (one, or two for a slow move) or "path": the same for every
    row, "marks": [item ids], "keep": [[item id, row], ..] (from that row on the item stays where it is then), "sub"}]}.
    Writes <out>/<name>.mp4 (30 fps) and <name>.json (row of every frame, pixel corners of the marked items)."""
    import shutil
    import subprocess

    import omni.replicator.core as rep
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    spec = json.load(open(os.environ["U1_PLAY"]))
    d = np.load(spec["rec"])
    BX, AR = d["boxes"], d["arm"]
    ev = json.load(open(os.path.splitext(spec["rec"])[0] + "_events.json"))
    os.makedirs(spec["out"], exist_ok=True)

    def op(path):
        x = UsdGeom.Xformable(st.GetPrimAtPath(path))
        x.ClearXformOpOrder()
        return x.AddTransformOp()

    def put(o, M):
        o.Set(Gf.Matrix4d(M.T.tolist()))

    b_op = [op(f"/World/Boxes/b{b['id']}") for b in items]
    e_op, c_op = op("/World/EOAT"), op("/World/ShowCam")
    links = [ln for ln in ("base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6", "tool0") if st.GetPrimAtPath(f"/World/Show/arm/{ln}").IsValid()]
    l_op = {ln: op(f"/World/Show/arm/{ln}") for ln in links}
    y_ops = []  # everything that rides on the mobile base
    for nm in ("base", "baseTop", "bumperF", "bumperR", "wheel0", "wheel1", "wheel2", "wheel3", "lidarF", "beacon", "arm"):
        o = UsdGeom.Xformable(st.GetPrimAtPath(f"/World/Show/{nm}")).GetOrderedXformOps()[0]
        y_ops.append((o, Gf.Vec3d(o.Get())))
    y0 = float(SHOW["base"][1, 3])
    for c in st.GetPrimAtPath("/World/Show").GetChildren():  # no conveyor in these runs
        if c.GetName().startswith("conv"):
            c.SetActive(False)
    for path, k in (("/World/Dome", 0.7), ("/World/Show/DockLight", 0.45), ("/World/L0", 0.55), ("/World/L1", 0.55)):  # white walls clip otherwise
        a = st.GetPrimAtPath(path).GetAttribute("inputs:intensity")
        a.Set(a.Get() * k)
    paint = UsdShade.Material.Define(st, "/World/Looks/ArmOrange")  # the asset is plain white and gets lost in front of the wall
    s_ = UsdShade.Shader.Define(st, "/World/Looks/ArmOrange/S")
    s_.CreateIdAttr("UsdPreviewSurface")
    s_.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.22, 0.02))
    s_.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    paint.CreateSurfaceOutput().ConnectToSource(s_.ConnectableAPI(), "surface")
    for ln in ("link_1", "link_2", "link_3", "link_4", "link_5"):
        UsdShade.MaterialBindingAPI.Apply(st.GetPrimAtPath(f"/World/Show/arm/{ln}")).Bind(paint, UsdShade.Tokens.strongerThanDescendants)
    foc = UsdGeom.Camera(st.GetPrimAtPath("/World/ShowCam")).GetFocalLengthAttr()
    rp = rep.create.render_product("/World/ShowCam", resolution=res)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(rp)
    rep.orchestrator.set_capture_on_play(False)
    held_rows = np.zeros(len(BX), bool)
    seek_rows = np.zeros(len(BX), bool)
    for a, b in zip(ev, ev[1:] + [dict(f=len(BX))]):
        if a["ev"] == "held":
            held_rows[a["f"]:b["f"]] = True
        elif a["ev"] in ("approach", "grip"):
            seek_rows[a["f"]:b["f"]] = True
    last_led = [None]

    kept = {}  # item index -> last row it moves in

    def pose(f):
        for o, b in zip(b_op, (BX[min(f, kept.get(j, f))][j] for j in range(BX.shape[1]))):
            put(o, _mat(b[:3] if b[0] < 4 else [0, 0, -50], b[3:]))
        a = AR[f]
        put(e_op, _mat(a[:3], a[3:7]))
        for o, v in y_ops:
            o.Set(Gf.Vec3d(v[0], v[1] + float(a[13]) - y0, v[2]))
        for ln in links:
            p, R = SHOW["ks"].compute_forward_kinematics(ln, a[7:13].astype(float))
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = np.asarray(R), np.asarray(p)
            put(l_op[ln], M)
        s = "hold" if held_rows[f] else ("seek" if seek_rows[f] else "off")
        if s != last_led[0]:
            for b_ in leds:
                b_.Bind(led_mats[s])
            last_led[0] = s

    for sh in spec["shots"]:
        if os.path.exists(os.path.join(spec["out"], sh["name"] + ".mp4")):
            continue
        rows, bl = sh["rows"], int(sh.get("blend", 1))
        acc = np.zeros((res[1], res[0], 3), "u2")
        path, cams = sh.get("path"), sh.get("cam")
        out = os.path.join(spec["out"], sh["name"])
        kept.clear()
        kept.update({[b["id"] for b in items].index(i): r for i, r in sh.get("keep", [])})
        px = {i: [] for i in sh.get("marks", [])}
        ff = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{res[0]}x{res[1]}",
                               "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], stdin=subprocess.PIPE)
        for n, f in enumerate(rows):
            u = n / max(1, len(rows) - 1)
            u = u * u * (3 - 2 * u)
            c = path[n] if path else [np.asarray(cams[0][i], float) * (1 - u) + np.asarray(cams[-1][i], float) * u for i in range(3)]
            C = _look(c[0], c[1])
            put(c_op, C)
            foc.Set(float(c[2]))
            pose(f)
            if n == 0:
                for _ in range(8):  # let materials and temporal filters settle on the new view
                    app.update()
                    rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            rep.orchestrator.step(rt_subframes=int(sh.get("sub", 4)), delta_time=0.0, pause_timeline=False)
            acc += rgb.get_data()[:, :, :3]
            if n % bl == bl - 1:
                ff.stdin.write((acc // bl).astype("u1").tobytes())
                acc[:] = 0
            Ci, k_ = np.linalg.inv(C), float(c[2]) / 20.955 * res[0]
            for i in px:
                j = [b["id"] for b in items].index(i)
                h = np.array([items[j]["w"], items[j]["d"], items[j]["h"]]) / 2
                M = _mat(BX[f][j][:3], BX[f][j][3:])
                q = [(Ci @ M @ np.r_[np.array(s_) * h, 1.0]) for s_ in ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1), (-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1))]
                px[i].append([[round(res[0] / 2 + k_ * v[0] / -v[2], 1), round(res[1] / 2 - k_ * v[1] / -v[2], 1)] for v in q] if BX[f][j][0] < 4 else None)
        ff.stdin.close()
        ff.wait()
        json.dump(dict(rows=rows, marks=px), open(out + ".json", "w"))
        os.replace(out + ".tmp.mp4", out + ".mp4")
        print(f"[u1] shot {sh['name']} {len(rows)} frames", flush=True)
