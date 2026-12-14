# Stage 11 R3b movement guard: FAIL on dev, not used (run 2026-12-14, one run)

Rule: `../R3B_GUARD_RULE.md` (committed alone, c065623, before the code). Guard: a rep counts only if some joint angle
swings at least 20 degrees during it. Code: `src/live/movement_guard.py` (not connected to the live page),
`scripts/eval_reps_guard.py` (CPU, 0.2 min), tests `tests/test_movement_guard.py`. Outputs: `per_set.csv`,
`per_class.csv`, `summary.json`. Without the guard the script reproduces the R3b counts exactly on all 265 sets.

**The 20-degree threshold was chosen after seeing the live traces of 2026-12-14.** The results on those traces below are
therefore a description, not evidence that the guard works.

**Result: FAIL on both dev criteria.** MAE 0.97 -> **1.10** [0.90, 1.34] (limit 0.97) and 7 of 10 classes get worse.
Bias -0.07 -> -0.38. As the rule says: stopped, not wired into the live page, threshold unchanged, no second version.

| class | n | R3b MAE | guard MAE | bias R3b -> guard | sets better / worse | reps removed (not measurable) | |
|---|---|---|---|---|---|---|---|
| barbell_biceps_curl | 72 | 1.40 | 1.61 | +0.15 -> -0.28 | 3 / 13 | 31 (8) | worse |
| chest_fly_machine | 31 | 0.77 | 0.77 | -0.13 -> -0.32 | 3 / 3 | 6 (0) | same |
| deadlift | 29 | 0.55 | 0.59 | -0.14 -> -0.24 | 0 / 1 | 3 (0) | worse |
| lateral_raise | 12 | 0.67 | 0.83 | -0.33 -> -0.50 | 0 / 1 | 2 (0) | worse |
| leg_raises | 17 | 1.18 | 2.06 | -0.59 -> -1.82 | 1 / 6 | 21 (10) | worse |
| pull_up | 12 | 1.00 | 0.75 | +0.83 -> +0.58 | 1 / 0 | 3 (0) | better |
| push_up | 9 | 1.44 | 1.44 | -1.44 -> -1.44 | 0 / 0 | 0 (0) | same |
| squat | 26 | 0.65 | 0.69 | -0.12 -> -0.15 | 0 / 1 | 1 (0) | worse |
| tricep_dips | 13 | 1.00 | 1.08 | +0.54 -> +0.15 | 1 / 3 | 5 (3) | worse |
| tricep_pushdown | 24 | 0.54 | 0.58 | -0.29 -> -0.42 | 1 / 2 | 3 (3) | worse |

**What it removed:** 75 of 1,613 reps. 46 had a measured swing under 20 degrees (mostly 11 to 19), 24 had no joint angle
visible enough to measure, 5 were segments shorter than 0.6 s. Most were on sets that R3b counted correctly or too low.

**Live traces of 2026-12-14** (seen before the threshold was chosen; about 5 fps; counts by Rimsha where known):

| trace | R3b | with guard |
|---|---|---|
| standing still, 72 s | 29 | 1 (25 degrees, at the very end) |
| curls, 16 reps, then standing still | 19 | 16 |
| lateral raise, facing the camera | 11 | 10 |
| lateral raise, right side to the camera | 16 | 16 |

So the guard does what it was meant to do live, but costs real reps on the trimmed clips. Rule criterion 3 holds;
criterion 4 (a new standing-still run) was not tested, because the dev test failed first.

**Open:** R3b still counts false reps while a person stands still.
