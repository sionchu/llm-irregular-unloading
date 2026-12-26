"""Everything the film needs from the PC, small enough for git: python export.py [seed run]. Writes data\\ (npz, json).

  cell.npz     real wall, 30 poses a second: boxes (n, items, 7) int16 (mm, quaternion x 32767, w first), arm (n, 14), the row of every pose
  mind_NNN.npz the same for the previews made on image NNN, in the wall rebuilt from that image (only the images in MINDS)
  look_NNN.npz point cloud of image NNN: p int16 mm, rgb, item (id, 0 = none)
  rule0.json   the tries of the rule before its first pull on the same wall
  rule.npz     like cell.npz: the same wall unloaded by the rule (its events are in run.json)
  run.json     true items, items found in every image, events, decisions with their previews"""
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "sim"))
import u1_rgbd  # noqa: E402

SEED, RUN = (sys.argv[1:] + ["300", "agent_opus_56see"])[:2] if len(sys.argv) > 1 else ("300", "agent_opus_56see")
REC, OUT = os.path.join(REPO, "video", "rec"), os.path.join(HERE, "data")
TAPE = sorted(glob.glob(os.path.join(REPO, "data", "cell", f"{RUN}_{SEED}", "*")))[-1]
MINDS, LOOKS = (0, 5), {0: 2, 1: 4, 2: 4, 3: 4, 4: 4, 5: 3, 6: 4}  # image -> every n-th pixel
r3 = lambda a: np.round(np.asarray(a, float), 4).tolist()


def load(f):
    return json.load(open(f, encoding="utf8"))


def poses(src, dst):
    d = np.load(src)
    B, A = d["boxes"], d["arm"]
    rows = np.arange(0, len(B), 2)
    q = np.concatenate([np.clip(B[rows, :, :3] * 1000, -32000, 32000), B[rows, :, 3:] * 32767], -1).round().astype("i2")
    np.savez_compressed(dst, boxes=q, arm=A[rows].astype("f4"), rows=rows.astype("i4"))
    return len(rows)


def cloud(t, step):
    z = np.load(f"{TAPE}/t{t:03d}.npz")
    a = pickle.load(open(f"{TAPE}/t{t:03d}_items.pkl", "rb"))
    known = [o for o in load(f"{TAPE}/t{t:03d}_items.json")["items"] if o["age"] == 0]
    lab = np.zeros(z["depth"].shape, "u1")
    for o in a["items"]:
        d = [np.linalg.norm(np.subtract(k["face"], o["face"])) for k in known]
        i = int(np.argmin(d))
        assert d[i] < 0.1, (t, d[i])
        n = lab.shape[0] // o["mask"].shape[0]  # masks come at half the image size
        lab[np.repeat(np.repeat(o["mask"], n, 0), n, 1)] = known[i]["id"]
    sensor = str(z["sensor"])
    P = u1_rgbd.cloud(z["depth"] * a["scale"], u1_rgbd.intrinsics(sensor), u1_rgbd.look_at(u1_rgbd.EYE, u1_rgbd.TGT))
    s = (slice(step // 2, None, step),) * 2
    P, C, L = P[s].reshape(-1, 3), z["rgb"][s].reshape(-1, 3), lab[s].ravel()
    ok = np.isfinite(P).all(1)
    np.savez_compressed(f"{OUT}/look_{t:03d}.npz", p=(P[ok] * 1000).round().astype("i2"), rgb=C[ok], item=L[ok])
    return int(ok.sum())


def rule_first():
    """What the rule tried before its first pull on the same wall, with the item numbers of the film's first picture (each run numbers its own)."""
    rule = "agent_ruleprev_seefull"
    item = lambda f: {o["id"]: np.array(o["c"]) for o in load(f)["items"]}
    mine = item(f"{TAPE}/t000_items.json")
    same = {}
    for i, c in item(sorted(glob.glob(os.path.join(REPO, "data", "cell", f"{rule}_{SEED}", "*")))[-1] + "/t000_items.json").items():
        j = min(mine, key=lambda k: np.linalg.norm(mine[k] - c))
        if np.linalg.norm(mine[j] - c) < 0.05:
            same[i] = j
    calls = load(f"{REPO}/data/results_irregular/{rule}_{SEED}_trace.json")[0]["calls"]
    return [dict(item=same[c["item"]], result=c["result"], fell=sorted(same[i] for i in c["would_fall"] if i in same)) for c in calls]


def main():
    os.makedirs(OUT, exist_ok=True)
    json.dump(rule_first(), open(f"{OUT}/rule0.json", "w"), separators=(",", ":"))
    trace = load(f"{REPO}/data/results_irregular/{RUN}_{SEED}_trace.json")
    res = load(f"{REPO}/data/results_irregular/{RUN}_{SEED}.json")
    looks = {}
    for f in sorted(glob.glob(f"{TAPE}/t*_items.json")):
        looks[int(os.path.basename(f)[1:4])] = [dict(id=o["id"], kind=o["kind"], c=r3(o["c"]), R=r3(o["R"]), size=r3(o["size"]), age=o["age"]) for o in load(f)["items"]]
    turns = [[dict(tool=c["tool"], item=c["args"].get("item"), face=c["args"].get("face"), result=c.get("result"), fell=c.get("would_fall") or [])
              for c in d["calls"] if c["tool"] in ("preview_grasp", "execute_grasp", "hand_off")] for d in trace]
    out = dict(seed=int(SEED), run=RUN, truth=[dict(id=b["id"], kind=b["kind"], size=r3(b["size"])) for b in load(f"{TAPE}/t000_truth.json")], looks=looks,
               turns=turns, log=res["log"], total={k: v for k, v in res.items() if k != "log"}, ev=dict(cell=load(f"{REC}/see{SEED}_cell_events.json")))
    print("cell", poses(f"{REC}/see{SEED}_cell.npz", f"{OUT}/cell.npz"))
    print("rule", poses(f"{REC}/rule{SEED}_cell.npz", f"{OUT}/rule.npz"))
    out["ev"]["rule"] = load(f"{REC}/rule{SEED}_cell_events.json")
    for t in MINDS:
        f = f"{REC}/see{SEED}_mind_{t:03d}"
        if os.path.exists(f + ".npz"):
            out["ev"][f"mind_{t:03d}"] = load(f + "_events.json")
            print("mind", t, poses(f + ".npz", f"{OUT}/mind_{t:03d}.npz"))
    for t, s in LOOKS.items():
        print("look", t, cloud(t, s))
    json.dump(out, open(f"{OUT}/run.json", "w", encoding="utf8"), ensure_ascii=False, separators=(",", ":"))
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
