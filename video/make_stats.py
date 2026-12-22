# Per-wall stats for the video -> data/vid_stats.json
import json, os
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = os.path.join(REPO, 'data', 'results_irregular')
OUT = os.path.join(REPO, 'data', 'vid_stats.json')
# wall run times came from the run logs, which are not committed: keep the recorded values
times = {(m, r['seed']): r['run_s'] for m, rows in json.load(open(OUT)).items() for r in rows}
out = {}
for method, seeds in [('ikrule', range(300, 310)), ('ikrule_lift', range(300, 310)), ('opus', [300]), ('opus_v2', [300]),
                      ('astra_v3lift', range(300, 310)), ('astra_v3prev', range(300, 305))]:
    rows = []
    for s in seeds:
        p = f'{R}/agent_{method}_{s}.json'
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        tp = f'{R}/agent_{method}_{s}_trace.json'
        t = json.load(open(tp)) if os.path.exists(tp) else []
        rows.append(dict(seed=s, n=d['n_boxes'], picked=d['picked'], fell=d['boxes_fell'], handoff=d.get('n_handoff', 0),
                         lat=round(d.get('decision_latency_s') or 0, 1), decisions=len(t),
                         tok_in=sum((r.get('tok_in') or 0) for r in t), tok_cached=sum((r.get('tok_cached') or 0) for r in t),
                         tok_out=sum((r.get('tok_out') or 0) for r in t), cost=round(d.get('agent_cost_usd') or 0, 2),
                         n_preview=d.get('n_preview', 0), run_s=times.get((method, s))))
    out[method] = rows
json.dump(out, open(OUT, 'w'), indent=1)
for m, rows in out.items():
    tot = lambda k: sum((r[k] or 0) for r in rows)
    print(m, 'walls', len(rows), 'picked', tot('picked'), '/', tot('n'), 'fell', tot('fell'), 'ho', tot('handoff'),
          'dec', tot('decisions'), 'tok_in', tot('tok_in'), 'cached', tot('tok_cached'), 'out', tot('tok_out'), 'cost', round(tot('cost'), 2),
          'run_s', [r['run_s'] for r in rows], 'lat', [r['lat'] for r in rows])
