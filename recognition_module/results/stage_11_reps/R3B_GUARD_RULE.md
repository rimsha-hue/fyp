# Stage 11 R3b movement guard: decision rule (written 2026-12-14, before any guard code)

R3b is frozen for trimmed clips (`r3b/frozen_config.json`). Live on `/test` it counts reps while the person stands still,
because method A has no minimum movement: its peaks only need to stand out relative to the signal's own range. The guard
is a separate check after R3b. No R3b setting, constant or file in `frozen_config.json` changes.

Approved by Rimsha on 2026-12-14. This file is committed alone. Nothing in it changes after the dev numbers are seen.

## 1. Seen before writing (the 20 degrees is not a blind choice)

**The 20-degree threshold was chosen after seeing today's four live traces** (`/test`, about 5 fps, one person). A quick
look at the largest joint-angle swing within each counted rep showed:
- standing still, 72 s: 29 counted reps; 25 moved 9 degrees or less, 3 could not be measured, 1 moved 25 degrees;
- curls: 16 real reps by Rimsha's count, 19 counted; the 3 counted after the curls had ended moved 12 degrees or less;
- the same table for two lateral raise runs (11 and 16 counted).

The value itself was not fitted to them: it is R3b's existing `min_range_deg`, the lowest `min_prominence` in
`reps.yaml`. But it was known to separate these traces, so **they cannot confirm the guard**.

Also seen: the R3b dev results per class, and the elbow swing per counted rep on the 72 dev curl sets (a frame-rate
check on the same day). Not looked at: any swing for the other nine classes, and any dev count with a swing threshold.

## 2. The guard

For every rep that method A confirms, using its own `t_start` and `t_end`:
- **Signals:** the 9 joint angles of the R3b fallback (`angle_signals`: elbow, shoulder, hip, knee left and right, angle
  between the upper arms), with its visibility limit (all landmarks >= 0.5).
- **Frames:** from 0.3 s before `t_start` to `t_end`, plus the nearest body frame on each side. Nothing later is used, so
  live and offline agree.
- **Usable signal:** valid in at least half of those body frames and in at least 3 of them.
- **Swing:** linear interpolation on a 30 fps grid, centred 0.3 s moving average (edges padded), then maximum minus
  minimum between `t_start` and `t_end`.
- **Decision:** the rep counts if the largest swing over the usable signals is **>= 20 degrees**. If no signal is usable,
  it does not count.

The recognised label is not used. The short-clip fallback keeps its trigger (method A's own total, before the guard, is
0 or 1) and its own 20-degree range check. Final count = reps that pass, or max(reps that pass, fallback) if the fallback
was triggered. The guard can only lower R3b's count.

## 3. Dev test (one run, no grid)

- Data and protocol: as R3b. 245 primary sets, count table sha256 `2121936e...c58c`, `final_b1` traces, gated live path.
- **Never read:** Fit3D s08-s11, locked test v2, the spent Stage 9 test clips.
- Before scoring: with the guard off, the code must give R3b's count on all 265 sets; otherwise the run stops.
- **Every class is reported separately:** n, MAE and bias before and after, sets changed, sets better and worse, reps
  removed, and how many of those could not be measured.

## 4. Pass criterion (point estimates; all must hold)

1. **Overall dev MAE <= 0.97** (R3b: 237 / 245 = 0.9673).
2. **No class gets worse:** each class's MAE <= its R3b value, no tolerance.

| class | n | R3b MAE |
|---|---|---|
| barbell_biceps_curl | 72 | 1.4028 |
| chest_fly_machine | 31 | 0.7742 |
| deadlift | 29 | 0.5517 |
| lateral_raise | 12 | 0.6667 |
| leg_raises | 17 | 1.1765 |
| pull_up | 12 | 1.0000 |
| push_up | 9 | 1.4444 |
| squat | 26 | 0.6538 |
| tricep_dips | 13 | 1.0000 |
| tricep_pushdown | 24 | 0.5417 |

3. **Today's curl trace:** the guarded count is no further from 16 than R3b's count (19).
4. **A new standing-still run** of at least 30 s, recorded after the guard exists: 0 or 1 reps per 30 s. Today's
   standing-still trace is reported but does not count as this test.

## 5. What happens

- **If any class gets worse (or 1 or 3 fails): stop and report.** The guard is not wired into the live page. The
  threshold, the signals and the other numbers above are not changed, and no second version is tried on these sets.
- If 1 to 3 hold: the guard goes live behind `COACH_REPS_R3B` (default off), with R3b's own count kept in the trace and
  the run log. It stays provisional until 4 is tested.
- A coding error (code that does not do what this file says) may be fixed and is then reported. A bad number is not one.

## 6. Known limits

- The dev traces were used to tune R3b and `final_b1` was trained on those clips. They all contain exercise, so they show
  what the guard costs, not what it gains.
- The live traces are one person on one day. Movement that is not exercise (walking, reaching) can exceed 20 degrees and
  will still be counted.
