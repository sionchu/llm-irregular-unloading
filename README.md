# LLM as a pick decider for irregular truck unloading (Isaac Sim)

A KR210 with a suction pad unloads messy box walls (mixed sizes, boxes leaning on each other).
The LLM does not move joints. It chooses the next box through MCP tools and can hand a box off to a person.

![contact sheet](media/c8_KO.jpg)

## Result (simulation only)

Same 5 walls, 212 items:

| Decider | Picked | Fell | Hand-offs |
|---|---|---|---|
| Rule ("top-front first") | 123 (58.0%) | 107 | 0 |
| LLM (GPT-6 Astra) | 172 (81.1%) | 56 | 20 |
| LLM + physics preview tool | 175 (82.5%) | 8 | 35 |
| Rule + physics preview, no LLM | 184 (86.8%) | 14 | 24 |
| Rule + physics preview, at most 3 previews per decision | 172 (81.1%) | 8 | 38 |

The gain comes from the physics preview, not from the LLM: with the same tools, a fixed rule picks as many boxes.
It used 672 previews (406 with the cap) against 257 for the LLM, and still decided faster: 6-14 min per wall (4-10 with the cap) against 33-70.
One run per wall. The preview runs on the simulator's own state, so it is better than a real digital twin would be.
It is not perfect: on wall 300 one pick that previewed clean dropped 8 boxes.

### With the real arm in physics

Above, only the suction pad moves in physics; the arm is an IK reachability check. `run.ps1 -Arm` (`sim/u1_arm.py`) drives the KR210 joints instead:
speed-limited joints, and the arm collides with boxes and container. Same 5 walls, 212 items, one run each ([video, Korean](media/arm_unload_KO.mp4), [raw clip](media/kr210_physical_arm.mp4)):

| Decider, physical arm | Picked | Fell | Hand-offs | Previews | Decision |
|---|---|---|---|---|---|
| Rule, lift then pull | 84 (39.6%) | 98 | 0 | 0 | - |
| Rule + preview, at most 3 per decision | 127 (59.9%) | 60 | 57 | 374 | 16-36 s |
| Rule + preview, no cap | 150 (70.8%) | 59 | 29 | 654 | 32-50 s |
| Claude Opus 5.6 + camera photo + preview | 169 (79.7%) | 42 | 19 | 715 | 35-74 s |
| Claude Opus 5.6 + preview, no photo (`-Vision -Blind`) | 174 (82.1%) | 42 | 18 | 727 | 32-64 s |

The photo showed no benefit: 169 picked with it, 174 without, same drops. The scene table already gives exact positions and sizes, so this says nothing about a robot that has to find the boxes itself.
With a similar number of previews (715 and 727 against 654) both Opus runs beat the uncapped rule on all 5 walls, by 19 and 24 items in total.
One run per wall, and the same grasp does not always end the same way, so a gap of 5 items is within what chance could give.
Fell counts items that dropped after a pick or after a hand-off was taken out of the wall (rule + preview: 49 of its 60 after a hand-off). The pad-only table above
does not count drops after hand-offs, so its hand-off rows are too low. It was also measured before a preview bug was fixed (each rollback shifted the wall a little and this added up).
Pad only, rule + preview (max 3) after the fix: 169 picked, 8 fell including after hand-offs, 43 hand-offs.

Still idealised: unlimited motor torque, perfect gravity compensation, the base slides on a rail, a picked box disappears instead of being placed,
and item numbers, sizes and positions come from the simulator (the photo is extra input, not the detector).

`viewer/` steps through every Opus decision: photo, checks, previews, reason, outcome. Data in `viewer/run_opus56/`; to open it, copy `viewer/index.html` there and serve the folder.

- Claude Opus on wall 1 handed 18 of 44 boxes to a person (too conservative).
- Closed-loop rule baselines and VLA/VLM baselines (SmolVLA, Qwen3-VL-8B) are in `data/cl_compare.json`.

Limits: simulation only, perception uses simulator ground truth (no camera yet), 38–80 s per LLM decision. Not tested on a real robot.

## MCP tools given to the LLM

1. Read the wall: boxes, poses, support graph (what rests on what).
2. Check a grasp: IK reachability, pad collision, suction coverage.
3. Preview: run the grasp on a physics copy of the scene, report what falls, roll back.
4. Execute, or hand off to a person.

## Layout

- `sim/` Isaac Sim code: `u1_sim_cl.py` (sim, tools, decision loops, replay), `u1_mcp.py` (tools for the LLM), `u1_planners.py` and `u1_rule.py` (rules), `u1_walls*.py` (wall generators), `u1_llm_prompt.py` and `u1_qwen.py` (image-only VLM baseline). `run.ps1` runs every experiment.
- `sim/analysis/` summary tables from the results. No Isaac Sim needed.
- `data/` walls, plans, results and summaries. `agent_*_trace.json` holds every decision and tool call.
- `video/` Remotion 4 project for the KO/EN explainer video, plus the scripts that record its clips.
- `media/` stills and the physical-arm video.

## Running

Requires a local Isaac Sim install and Windows PowerShell. The LLM runs also need the Codex or Claude Code CLI signed in.

```powershell
# rule with lift-then-pull on walls 300-304 (no LLM). Header of run.ps1 lists the command behind every result name.
powershell -File sim\run.ps1 -Agent ikrule -Tag _lift
# summary table
$env:U1_SC = 'irregular'; python sim\analysis\u1_summary.py
# record clips from logged runs, then render the video
powershell -File video\render_clips.ps1
# physical-arm video: re-run the logged runs with physics, record every pose, render the recording
powershell -File video\render_arm.ps1
```

Results already in `data/` are skipped: use another `-Tag` or `-Seeds` to run again.
Pass `-Isaac <path to python.bat>` if Isaac Sim is not in `C:\isaacsim`.
Re-running a logged physical-arm run repeats it exactly: on wall 302 all 26 rule steps, 38 Opus steps and 358 preview calls came out the same.
Fonts and rendered clips are not committed (see `video/public/README.md`).
