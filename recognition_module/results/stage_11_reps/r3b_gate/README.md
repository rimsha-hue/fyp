# Stage 11 R3b movement gate (5 s): FAIL on dev by the per-class criterion, not used (run 2026-12-14, one run)

Rule: `../R3B_GATE_RULE.md` (committed alone, 9e2f68e, before the code). A rep under 20 degrees counts only within 5 s of
a rep of at least 20 degrees; after that the set is closed for counting until the next big rep. Code: `MovementGate` in
`src/live/movement_guard.py` (not connected to the live page), `scripts/eval_reps_gate.py`, tests
`tests/test_movement_guard.py`. Before scoring, R3b and the first guard were reproduced exactly on all 265 sets.

**Second version on the same dev sets** (the first guard failed, `../r3b_guard`), and the **20 degrees was chosen after
seeing the live traces of 2026-12-14**.

**Result: criterion 1 passes, criterion 2 fails, so the rule fails.** Overall MAE 0.967 -> **0.959** [0.78, 1.19] (limit
0.97), but 4 of 10 classes get worse and the rule allows none. Stopped: not wired in, nothing changed, no third version.

| class | n | R3b MAE | first guard | gate MAE | bias R3b -> gate | sets better / worse | reps removed (not measurable) | total error | |
|---|---|---|---|---|---|---|---|---|---|
| barbell_biceps_curl | 72 | 1.403 | 1.611 | 1.417 | +0.15 -> -0.06 | 2 / 5 | 15 (5) | +1 | **worse** |
| chest_fly_machine | 31 | 0.774 | 0.774 | 0.742 | -0.13 -> -0.23 | 2 / 1 | 3 (0) | -1 | better |
| deadlift | 29 | 0.552 | 0.586 | 0.552 | -0.14 -> -0.21 | 1 / 1 | 2 (0) | 0 | same |
| lateral_raise | 12 | 0.667 | 0.833 | 0.750 | -0.33 -> -0.42 | 0 / 1 | 1 (0) | +1 | **worse** |
| leg_raises | 17 | 1.176 | 2.059 | 1.235 | -0.59 -> -1.00 | 2 / 3 | 7 (4) | +1 | **worse** |
| pull_up | 12 | 1.000 | 0.750 | 0.750 | +0.83 -> +0.58 | 1 / 0 | 3 (0) | -3 | better |
| push_up | 9 | 1.444 | 1.444 | 1.444 | -1.44 -> -1.44 | 0 / 0 | 0 (0) | 0 | same |
| squat | 26 | 0.654 | 0.692 | 0.692 | -0.12 -> -0.15 | 0 / 1 | 1 (0) | +1 | **worse** |
| tricep_dips | 13 | 1.000 | 1.077 | 0.923 | +0.54 -> +0.31 | 1 / 1 | 3 (2) | -1 | better |
| tricep_pushdown | 24 | 0.542 | 0.583 | 0.500 | -0.29 -> -0.33 | 1 / 0 | 1 (1) | -1 | better |

"Total error" = change in the summed absolute error, in reps. Each of the four classes is worse by one rep in total; over
all 245 sets the sum goes from 237 to 235. These differences are far smaller than the uncertainty, in both directions:
the run shows neither a gain nor a real loss on trimmed clips. The criterion was set without tolerance beforehand and is
applied as written. The gate removes 36 of 1,613 reps (the first guard: 75).

**Live traces of 2026-12-14** (seen before the rule, so a description, not a test; counted offline):

| trace | R3b | first guard | gate |
|---|---|---|---|
| standing still, 72 s | 29 | 1 | 1 |
| stand 21 s, pushdowns, stand 42 s | 24 (16 false) | 5 | 9 (2 false) |
| 16 curls, then standing still | 19 | 16 | 17 |
| lateral raise, facing the camera (about 5 fps) | 11 | 10 | 11 |
| lateral raise, facing the camera (about 11 fps) | 19 | 18 | 19 |
| lateral raise, right side | 16 | 16 | 16 |

Criterion 3 holds (17 against 19, true 16). Criterion 4 (new standing-still run) was not tested: it needs the gate live.
