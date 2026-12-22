"""Physical KR210 L150 for u1_sim_cl.py (U1_ARM=1): official Isaac asset as a 6-joint articulation on a linear base axis.
The pad is bolted to the flange, every motion is a joint trajectory inside the joint speed limits, and all links collide
with the items and the container. Without U1_ARM the pad flies on its own and KR210 IK is only a reachability check.

Still idealised: gravity compensation is perfect (arm gravity off), motor torque is not limited, the base is a rail, not
wheels, and the picked item is taken off the pad after the retreat instead of being set down on a conveyor."""
import os

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation, Slerp

USD = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Robots/Kuka/KR210_L150/kr210_l150.usd"
LULA = r"C:\isaacsim\extsDeprecated\isaacsim.robot_motion.motion_generation\motion_policy_configs\Kuka\kr210"
JOINTS = [f"joint_a{i}" for i in range(1, 7)]
VMAX = np.radians([123.0, 115.0, 112.0, 179.0, 172.0, 219.0])  # asset joint limits (KUKA data sheet speeds)
LINKS = [f"link_{i}" for i in range(1, 7)]
SPEED = 0.8  # share of the joint speed limit a trajectory may use
BASE_Z, BASE_V = 0.62, 0.5  # arm foot height (m), base speed (m/s)
HOME = np.array([0.0, -0.65, 1.0, 0.0, -0.35, 0.0])  # tucked: pad 1.43 m in front of the base axis, facing the wall
PHOTO = HOME + np.radians([float(os.environ.get("U1_PHOTO", "-55")), 0, 0, 0, 0, 0])  # arm swung aside so the door camera sees the wall
SEEDS = [np.array(v) for v in ([0.0, -0.6, 0.9, 0.0, 0.6, 0.0], [0.0, -1.0, 1.4, 0.0, -0.4, 0.0], [0.0, -0.3, 0.3, 0.0, 1.2, 0.0],
                               [0.8, -0.6, 0.9, 0.0, 0.6, 0.0], [-0.8, -0.6, 0.9, 0.0, 0.6, 0.0],
                               [0.0, -0.6, 0.9, 1.5, 0.6, -1.5], [0.0, -0.6, 0.9, -1.5, 0.6, 1.5])]


def _T(R, p):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p
    return M


RE = Rotation.from_euler("y", 90, degrees=True)  # tool0 +X = flange normal -> pad +Z
TOOL = _T(np.eye(3), [0, 0, -0.20]) @ np.linalg.inv(_T(RE.as_matrix(), [0, 0, 0]))  # pad frame -> tool0
RB = Rotation.from_euler("z", 90, degrees=True).as_matrix()


class Arm:
    def __init__(self, st, base_y):
        """Author the arm on the stage. Call before the simulation is set up, then start() once it runs."""
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

        self.ks = LulaKinematicsSolver(robot_description_path=os.path.join(LULA, "rmpflow", "kuka_kr210_robot_description.yaml"),
                                       urdf_path=os.path.join(LULA, "kr210.urdf"))
        self.y0 = self.y = float(base_y)
        self.q = np.zeros(6)
        x = UsdGeom.Xform.Define(st, "/World/Arm")
        x.AddTranslateOp().Set(Gf.Vec3d(0, self.y0, BASE_Z))
        x.AddRotateZOp().Set(90.0)
        x.GetPrim().GetReferences().AddReference(USD)
        for p in Usd.PrimRange(x.GetPrim()):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
            if p.GetName() in JOINTS:
                d = UsdPhysics.DriveAPI(p, "angular")
                d.CreateTypeAttr("acceleration")
                d.CreateStiffnessAttr(1.0e4 * np.pi / 180)  # USD angular gains are per degree
                d.CreateDampingAttr(200.0 * np.pi / 180)
        # link surface points (collision mesh vertices, link frame) for the clearance check
        self.pts, rng = {}, np.random.default_rng(0)
        for ln in LINKS:
            m = UsdGeom.Mesh(st.GetPrimAtPath(f"/World/Arm/{ln}/collisions"))
            P = np.array(m.GetPointsAttr().Get(), float)
            L = np.array(UsdGeom.Xformable(m).GetLocalTransformation()).T
            P = P @ L[:3, :3].T + L[:3, 3]
            self.pts[ln] = P[rng.choice(len(P), 150, replace=False)] if len(P) > 150 else P
        # base axis: world -(fixed)- rail -(prismatic, local x = world +y)- base_link
        rail = UsdGeom.Xform.Define(st, "/World/Arm/rail")
        UsdPhysics.RigidBodyAPI.Apply(rail.GetPrim())
        UsdPhysics.MassAPI.Apply(rail.GetPrim()).CreateMassAttr(500.0)
        PhysxSchema.PhysxRigidBodyAPI.Apply(rail.GetPrim()).CreateDisableGravityAttr(True)
        UsdPhysics.Joint(st.GetPrimAtPath("/World/Arm/root_joint")).GetBody1Rel().SetTargets(["/World/Arm/rail"])
        pj = UsdPhysics.PrismaticJoint.Define(st, "/World/Arm/joint_base")
        pj.CreateBody0Rel().SetTargets(["/World/Arm/rail"])
        pj.CreateBody1Rel().SetTargets(["/World/Arm/base_link"])
        pj.CreateAxisAttr("X")
        pj.CreateLowerLimitAttr(-3.0)
        pj.CreateUpperLimitAttr(3.0)
        d = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
        d.CreateTypeAttr("acceleration")
        d.CreateStiffnessAttr(1.0e4)
        d.CreateDampingAttr(200.0)
        # pad on the flange
        o = st.GetPrimAtPath("/World/EOAT")
        E = self.fk(self.q)
        x = UsdGeom.Xformable(o)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(Gf.Matrix4d(E.T.tolist()))
        fj = UsdPhysics.FixedJoint.Define(st, "/World/Arm/pad_mount")
        fj.CreateBody0Rel().SetTargets(["/World/Arm/link_6"])
        fj.CreateBody1Rel().SetTargets(["/World/EOAT"])
        fj.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0375 + 0.20, 0, -0.00023924))
        qx, qy, qz, qw = map(float, RE.as_quat())
        fj.CreateLocalRot0Attr().Set(Gf.Quatf(qw, qx, qy, qz))
        fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        fj.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

    def start(self):
        from isaacsim.core.experimental.prims import Articulation

        self.art = Articulation("/World/Arm")
        names = list(self.art.dof_names)
        self.idx = [names.index(j) for j in JOINTS] + [names.index("joint_base")]
        self.teleport(HOME, self.y)  # wait for the wall to settle with the pad well away from it

    # ---- state ----
    def _vec(self, q, y):
        v = np.zeros((1, len(self.idx)))
        v[0, self.idx] = np.r_[q, y - self.y0]
        return v

    def send(self, q, y, dq=None, dy=0.0):
        self.art.set_dof_position_targets(self._vec(q, y))
        self.art.set_dof_velocity_targets(self._vec(np.zeros(6) if dq is None else dq, self.y0 + dy))

    def teleport(self, q, y):
        self.q, self.y = np.array(q, float), float(y)
        self.art.set_dof_positions(self._vec(self.q, self.y))
        self.art.set_dof_velocities(self._vec(np.zeros(6), self.y0))
        self.send(self.q, self.y)

    def state(self):
        return self.q.copy(), self.y

    def error(self):
        """Pad position error against the commanded joints (m): large when a link is pushed or blocked."""
        v = self.art.get_dof_positions().numpy()[0][self.idx]
        return float(np.linalg.norm(self.fk(v[:6], self.y0 + v[6])[:3, 3] - self.fk(self.q)[:3, 3]))

    # ---- kinematics (world pad pose <-> joints) ----
    def _B(self, y):
        return _T(RB, [0, self.y if y is None else y, BASE_Z])

    def fk(self, q, y=None):
        p, R = self.ks.compute_forward_kinematics("tool0", np.asarray(q, float))
        return self._B(y) @ _T(np.asarray(R), np.asarray(p)) @ np.linalg.inv(TOOL)

    def ik(self, p, R, seed, y=None):
        t = np.linalg.inv(self._B(y)) @ _T(R.as_matrix(), p) @ TOOL
        x_, y_, z_, w_ = Rotation.from_matrix(t[:3, :3]).as_quat()
        q, ok = self.ks.compute_inverse_kinematics("tool0", t[:3, 3], np.array([w_, x_, y_, z_]), warm_start=seed,
                                                   position_tolerance=1e-3, orientation_tolerance=1e-2)
        if not ok:
            return None
        q = np.asarray(q, float)
        n = seed + (q - seed + np.pi) % (2 * np.pi) - np.pi
        return n if np.all(np.abs(n[[3, 5]]) < 6.1) else q

    def surface(self, q, y=None):
        """Points on the arm links (world) at joints q."""
        out = []
        for ln, P in self.pts.items():
            p, R = self.ks.compute_forward_kinematics(ln, np.asarray(q, float))
            M = self._B(y) @ _T(np.asarray(R), np.asarray(p))
            out.append(P @ M[:3, :3].T + M[:3, 3])
        P = np.concatenate(out)
        return P[(P[:, 1] > -1.5) | (P[:, 2] < 0.05)]  # nothing to hit elsewhere on the dock

    # ---- trajectories: arrays of joint positions, one row per 1/60 s ----
    def _timed(self, Q, secs):
        """Smooth start/stop over the joint polyline Q, stretched until every joint stays inside SPEED * VMAX."""
        Q = np.asarray(Q)
        u0 = np.linspace(0, 1, len(Q))
        n = max(2, int(secs * 60))
        while True:
            u = np.linspace(0, 1, n + 1)
            s = u * u * (3 - 2 * u)
            P = np.column_stack([np.interp(s, u0, Q[:, j]) for j in range(6)])
            r = np.max(np.abs(np.diff(P, axis=0)) * 60 / (SPEED * VMAX))
            if r <= 1.0:
                return P[1:]
            n = int(np.ceil(n * r * 1.02))

    def line(self, q0, p1, R1, y=None):
        """Straight pad line from joints q0 to pose (p1, R1): joint polyline, or None if IK fails or the arm would flip."""
        E = self.fk(q0, y)
        R0 = Rotation.from_matrix(E[:3, :3])
        sl = Slerp([0.0, 1.0], Rotation.concatenate([R0, R1]))
        n = max(2, int(np.ceil(max(np.linalg.norm(p1 - E[:3, 3]) / 0.02, (R1 * R0.inv()).magnitude() / 0.05))))
        Q = [np.asarray(q0, float)]
        for u in np.linspace(0, 1, n + 1)[1:]:
            q = self.ik(E[:3, 3] + (p1 - E[:3, 3]) * u, sl(u), Q[-1], y)
            if q is None or np.max(np.abs(q - Q[-1])) > 0.35:
                return None
            Q.append(q)
        return Q

    def plan_pick(self, y, R, first, path, retreat, secs, hits):
        """-> dict(pre, segs) or None. pre: joint moves (and a base move) up to `first`; segs: one trajectory per later waypoint.
        hits(points) -> list of what the points run into; a plan whose arm links hit anything is dropped."""
        self.why = []
        moved = abs(y - self.y) > 1e-3
        cand = []
        if not moved:
            Q = self.line(self.q, first, R)
            if Q is not None:
                cand.append((Q[-1], [Q], False))
        sols = []
        for s in [HOME] + SEEDS:
            q = self.ik(first, R, s, y)
            if q is not None and not any(np.max(np.abs(q - o)) < 0.02 for o in sols):
                sols.append(q)
        for q in sorted(sols, key=lambda q: np.linalg.norm(q - HOME)):
            cand.append((q, [[self.q, HOME], [HOME, q]], True))
        for q, pre, via_home in cand:
            qk, bad = q, []  # cheap look at the key poses before planning the whole motion
            for p_ in [first] + list(path)[1:] + list(retreat):
                qk = self.ik(p_, R, qk, y)
                bad = ["ik"] if qk is None else hits(self.surface(qk, y))
                if bad:
                    break
            if bad:
                self.why = sorted(set(map(str, bad)))
                continue
            segs, qc = [], q
            for p_, s_ in zip(list(path) + list(retreat), secs):
                Q = self.line(qc, p_, R, y)
                if Q is None:
                    break
                segs.append(self._timed(Q, s_))
                qc = Q[-1]
            else:
                pre_t = [self._timed(P, 0.6) for P in pre]
                ys = [self.y, y] if via_home else [y]
                bad = [h for T_, y_ in list(zip(pre_t, ys)) + [(T_, y) for T_ in segs]
                       for h in hits(np.concatenate([self.surface(q_, y_) for q_ in np.vstack([T_[::8], T_[-1:]])]))]
                if bad:
                    self.why = sorted(set(map(str, bad)))
                    continue
                return dict(pre=pre_t, segs=segs, base=(y, HOME) if via_home else None)
        return None
