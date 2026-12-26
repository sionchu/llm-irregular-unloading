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
and in the table above item numbers, sizes and positions come from the simulator (the photo is extra input, not the detector).

### Camera only, no simulator positions

In the runs above the deciders read exact positions and sizes from the simulator. `run.ps1 -See deepgl` takes that away. One program holds the real wall, takes the photo and depth image,
moves the arm and keeps the score. A second one finds the items: SAM 2.1 cuts the photo into pieces, and the depth points of each piece give position, tilt and front size (`sim/u1_see.py`).
A third one rebuilds the wall from those estimates before every decision, and checks, previews and decides there. It never reads the true wall.

![photo, depth and estimated items](media/camera_only.jpg)

[Film of wall 300](media/one_thought.mp4) (131 s): why a written path is not enough for a loose load, the rule and Opus on all five walls at once, then wall 300 from the inside: what the robot sees, guesses and tries before each pull, all 48 decisions, and one tube the rule gives to a person and Opus takes out. Every movement of the runs is replayed from the logs; the neat wall of the first seconds is drawn, not simulated.

Same 5 walls, 212 items, one run each. The depth camera is a model of an industrial one (3 mm accuracy at 3 m, class of the Mech-Eye DEEP-GL):

| Decider, physical arm | Positions from | Picked | Fell | Hand-offs |
|---|---|---|---|---|
| Rule, lift then pull | simulator | 84 (39.6%) | 98 | 0 |
| Rule, lift then pull | camera | 102 (48.1%) | 92 | 0 |
| Rule + preview, at most 3 per decision | simulator | 127 (59.9%) | 60 | 57 |
| Rule + preview, at most 3 per decision | camera | 112 (52.8%) | 57 | 71 |
| Rule + preview, no cap | simulator | 150 (70.8%) | 59 | 29 |
| Rule + preview, no cap | camera | 140 (66.0%) | 81 | 44 |
| Claude Opus 5.6 + photo + preview | simulator | 169 (79.7%) | 42 | 19 |
| Claude Opus 5.6 + photo + preview | camera | 167 (78.8%) | 66 | 24 |

Without the true positions Opus still picks as many items, but more of them fall first: 46 of its 167 had fallen and were taken from where they landed (27 of 169 with exact positions).
With a similar number of previews (1049 against 1002) it picked more than the uncapped rule on all 5 walls, 27 items in total, and let fewer fall.
Opus took 46-82 s per decision and about $38 at list price for the 5 walls; the uncapped rule took 31-58 s.
Whether the photo helps when positions come from the camera was not tested.

With at most 3 previews per decision, the preview adds 43 picks to the rule with exact positions but only 10 with the camera; it still cuts the falls from 92 to 57, at the price of 71 hand-offs.
A wall rebuilt from one view does not fall exactly like the real one: 46 items fell after picks that previewed clean, against 20 with exact positions.
That the rule alone picked more with the camera than with exact positions is most likely luck; there is one run per wall.

A cheaper camera, the model of a RealSense D455 (`-See d455`: noise 1 cm at 3 m, 1 % scale error, corrected with the known container walls), same walls and policies:

| Decider, camera only | Camera | Picked | Fell | Hand-offs | Tries without a grip |
|---|---|---|---|---|---|
| Rule, lift then pull | DEEP-GL | 102 (48.1%) | 92 | 0 | 36 of 138 |
| Rule, lift then pull | D455 | 75 (35.4%) | 107 | 0 | 117 of 192 |
| Rule + preview, at most 3 per decision | DEEP-GL | 112 (52.8%) | 57 | 71 | 31 of 143 |
| Rule + preview, at most 3 per decision | D455 | 97 (45.8%) | 63 | 77 | 114 of 211 |

With the D455 more than half of the grasps do not hold. The likely reason, not checked further: the pad stops where the camera puts the face, and that is off by more than the suction allows.

Assumed, not measured: how deep a box goes when only its front is visible (0.45 m) and its weight. Items that cannot stand alone in the rebuilt wall because of small errors get a weak spring.
The perception was tuned on walls 305-307, not on the 5 test walls. Photo and depth are simulated; no real camera was used.

`viewer/` steps through every Opus decision: photo, checks, previews, reason, outcome. Data in `viewer/run_opus56/`; to open it, copy `viewer/index.html` there and serve the folder.

- Claude Opus on wall 1 handed 18 of 44 boxes to a person (too conservative).
- Closed-loop rule baselines and VLA/VLM baselines (SmolVLA, Qwen3-VL-8B) are in `data/cl_compare.json`.

Limits: simulation only, most results use positions from the simulator (see "Camera only" for those that do not), no real camera, 38–80 s per LLM decision. Not tested on a real robot.

## MCP tools given to the LLM

1. Read the wall: boxes, poses, support graph (what rests on what).
2. Check a grasp: IK reachability, pad collision, suction coverage.
3. Preview: run the grasp on a physics copy of the scene, report what falls, roll back.
4. Execute, or hand off to a person.

## Layout

- `sim/` Isaac Sim code: `u1_sim_cl.py` (sim, tools, decision loops, replay), `u1_mcp.py` (tools for the LLM), `u1_rgbd.py` (camera models), `u1_see.py` (items from photo and depth), `u1_cell.py` (link between the real and the rebuilt wall), `u1_planners.py` and `u1_rule.py` (rules), `u1_walls*.py` (wall generators), `u1_llm_prompt.py` and `u1_qwen.py` (image-only VLM baseline). `run.ps1` runs every experiment.
- `sim/analysis/` summary tables from the results. No Isaac Sim needed.
- `data/` walls, plans, results and summaries. `agent_*_trace.json` holds every decision and tool call.
- `video/` Remotion 4 project for the KO/EN explainer video, plus the scripts that record its clips. `video/onetake/` the camera-only run as one continuous shot ([HyperFrames](https://github.com/heygen-com/hyperframes) page, `SPEC.md`).
- `media/` stills and the physical-arm video.

## Running

Requires a local Isaac Sim install and Windows PowerShell. The LLM runs also need the Codex or Claude Code CLI signed in.

```powershell
# rule with lift-then-pull on walls 300-304 (no LLM). Header of run.ps1 lists the command behind every result name.
powershell -File sim\run.ps1 -Agent ikrule -Tag _lift
# rule + preview from the camera alone (needs a system Python with torch and transformers for SAM 2.1), then the table
powershell -File sim\run.ps1 -Agent ruleprev -Preview -PrevK 3 -Tag _see -Arm -See deepgl
python sim\analysis\u1_see_compare.py 300 301 302 303 304
# summary table
$env:U1_SC = 'irregular'; python sim\analysis\u1_summary.py
# record clips from logged runs, then render the video
powershell -File video\render_clips.ps1
# physical-arm video: re-run the logged runs with physics, record every pose, render the recording
powershell -File video\render_arm.ps1
# camera-only film: replay the logged run from its saved messages, record every pose, render the film
powershell -File video\record_see.ps1 -To 8
powershell -Command "& video\record_see.ps1 -Seeds 301,302,303,304 -Roles cell; & video\record_see.ps1 -Seeds 300,301,302,303,304 -Roles cell -Run agent_ruleprev_seefull -Name rule"
powershell -File video\onetake\render.ps1
```

Results already in `data/` are skipped: use another `-Tag` or `-Seeds` to run again.
Pass `-Isaac <path to python.bat>` if Isaac Sim is not in `C:\isaacsim`.
Re-running a logged physical-arm run repeats it exactly: on wall 302 all 26 rule steps, 38 Opus steps and 358 preview calls came out the same.
Fonts and rendered clips are not committed (see `video/public/README.md`).
