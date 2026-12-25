# One thought: spec

GOAL: the viewer sees who does better (a fixed rule or Claude Opus 5.6, same five walls), then follows one decision from the inside (see, guess, choose, try, act, be wrong, look again) and knows what each part of the setup adds.
OUTPUT: HyperFrames, 1920 x 1080, 30 fps, ten small walls first, then one camera path without a cut in space.
TIME: 108 s.

LOOK
- Real wall: rendered by Isaac Sim from the recorded run, bright grey dock, orange arm.
- Head: warm near-black ground `#14110D`, cardboard paper `#E9DFCD`, ink edges 2.2 px. The wall fills 60-90 % of the frame height, never a small object in a void.
- Accent `#FF8A1F` = the item the thought is about. Second accent `#FF2F47` = falls. Nothing else is coloured.
- Type: Barlow Semi Condensed 600, 84 px (7.8 % of the height), hero words 122 px, one line of thought at a time, always at the lower left (112, 980); dark ink on the white wall of the dock, cream elsewhere. A small line under it only says whose numbers these are.

OBJECTS (recorded, not drawn by hand)
- ten walls = the recorded runs of both deciders, every wall in the same 7.5 s, one step at a time; the counts are those of the logs.
- red boxes in the rule's list = what fell in the rule's own tries before its first pull on the same wall.
- dots = depth image of the sensor, 600 x 500 for the first look; brightness from its photo.
- boxes = what the perception made of them, with the assumed 0.45 m depth; numbers = the numbers the model reads in its photo.
- tries = recorded previews 41, 56, 11 (21 was refused: no path for the arm); arm drawn as bones between the true joint positions.

MOTION
- Camera: monotone cubic through the keys in `film.py`; it stands still while a line of the sensor runs and while a pull is judged.
- Ten walls -> one: the walls run back to the start, then the tile of Opus and wall 300 grows to the full frame on the same picture.
- The time lapse stops at three decisions and gives the reason the model wrote down.
- Real -> head: the sensor's light line crosses the frame in 0.9 s, behind it only dots are left. Head -> real: the same frame, same camera, on the first frame of the pull.
- Words enter one by one, 0.14 s each, 0.055 s apart, blur 7 px -> 0, then stand still; exit 0.16 s.

SHOTS: `film.py` `build()` (frames), `KEYS` (camera), `TEXT` (words).

SOUND: a handful of effects, each on something visible (sensor line, numbers, suction, boxes landing at their recorded speed, every pick of the time lapse); what happens only in the head is muffled. No music (no source at hand).

BANNED: title card, captions that explain the picture, diagrams, code or logs, crossfades between scenes, glow, drifting text, corner labels, counters without a cause, a reason the model did not give.

QA: counts of the ten walls at the end = 140/81/44 and 167/66/24; last table = 102/92/0, 140/81/44, 167/66/24; sweep start/middle/end; 41 in the head and for real on the same frame; the eleventh fall; every "again"; 56 red boxes = six; tally = 40 out, 20 fell, 2 for a person.
