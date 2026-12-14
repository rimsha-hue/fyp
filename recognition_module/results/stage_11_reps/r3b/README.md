# Stage 11 R3b: short-clip fallback and per-class prom_frac (run 2026-12-14, one round)

Rule: `../R3B_RULE.md` (committed alone, 5075f07, before the code). Code: `src/live/counters_r3b.py`,
`scripts/eval_reps_r3b.py` (CPU, 1.2 min), tests `tests/test_counters_r3b.py`. Outputs: `grid.csv`, `per_set.csv`,
`summary.json`. With the changes switched off, the code reproduces the R3 counts exactly on all 265 sets.

**Result: PASS on dev.** MAE 1.08 -> **0.97** [0.78, 1.20] (245 sets, CI clustered by creator); no class worse. The
pass is narrow: the CI includes values above 1.0.

| class | n | R3 MAE | R3b MAE |
|---|---|---|---|
| barbell_biceps_curl | 72 | 1.40 | 1.40 |
| chest_fly_machine | 31 | 0.81 | 0.77 |
| deadlift | 29 | 0.76 | 0.55 |
| lateral_raise | 12 | 0.83 | 0.67 |
| leg_raises | 17 | 1.35 | 1.18 |
| pull_up | 12 | 1.17 | 1.00 |
| push_up | 9 | 2.00 | 1.44 |
| squat | 26 | 0.88 | 0.65 |
| tricep_dips | 13 | 1.00 | 1.00 |
| tricep_pushdown | 24 | 0.67 | 0.54 |

Exact 0.38 -> 0.44, within ±1 0.82 -> 0.84, bias -0.22 -> -0.07. Setting chosen without the scored creator: 0.971.

- **Per-class prom_frac had no effect:** the grid chose 0.25 for curl and leg_raises, the R3 value. The whole gain is
  the fallback: 25 sets triggered, 21 better, 4 the same, 0 worse (absolute error 49 -> 21).
- **Wrong joint on some sets:** the elbow was picked on a leg raise (S16_0016, 2 of 5) and a squat (squat_27, 4 of 3).
- **Limits:** dev MAE is tuned on these sets and `final_b1` was trained on them, so it is optimistic. Every dev clip
  contains a set, so false reps on idle video are untested.

## Freeze (Rimsha, 2026-12-14)

Frozen for **trimmed clips**: `frozen_config.json` (setting, code and table hashes). Nothing is tuned afterwards.
Live use is not validated; the demo flag is for trying it out. Fit3D s08-s11 and locked test v2 were not read.
