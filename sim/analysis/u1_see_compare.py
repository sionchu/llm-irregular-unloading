"""Camera-only runs against the same policy with exact poses, wall by wall, and how far the preview in the rebuilt wall can be trusted:
every executed pick had a preview without a fall, so each fall in the cell is one the preview missed.
usage: u1_see_compare.py 300 301 ... [--runs agent_ikrule_see agent_ruleprev_see ...]"""
import json
import os
import sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "results_irregular")
a = sys.argv[1:]
runs = a[a.index("--runs") + 1:] if "--runs" in a else ["agent_ikrule_see", "agent_ruleprev_see"]
seeds = [int(s) for s in (a[:a.index("--runs")] if "--runs" in a else a)]


def row(run, seed):
    f = os.path.join(D, f"{run}_{seed}.json")
    if not os.path.exists(f):
        return None
    r = json.load(open(f))
    log = r["log"]
    after = {b for e in log for b in e.get("fell_after") or []}
    fell = {b for e in log for b in e.get("fell") or []}
    tried = [e for e in log if e["result"] != "handoff"]
    return dict(boxes=r["n_boxes"], picked=r["picked"], fell=len(fell | after), handed=sum(e["result"] == "handoff" for e in log), left=len(r["left"]),
                tries=len(tried), no_grip=sum(e["result"] != "picked" for e in tried), bad=sum(bool(e.get("fell")) for e in tried),
                previews=r.get("n_preview") or 0)


print(f"{'run':38s} {'wall':>5s} " + " ".join(f"{k:>8s}" for k in ("boxes", "picked", "fell", "handed", "left", "tries", "no_grip", "bad", "previews")))
for run in runs:
    rows = [(s, row(run, s)) for s in seeds]
    rows = [(s, r) for s, r in rows if r]
    for s, r in rows + ([("all", {k: sum(r[k] for _, r in rows) for k in rows[0][1]})] if len(rows) > 1 else []):
        print(f"{run:38s} {s:>5} " + " ".join(f"{v:8d}" for v in r.values()))
