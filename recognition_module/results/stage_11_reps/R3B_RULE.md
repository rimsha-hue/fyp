# Stage 11 R3b: short-clip fallback and per-class prominence, decision rule (written 2026-12-14, before any R3b code)

Addendum to `R3_RULE.md`. R3 failed its pass criterion on dev (method A, MAE 1.08 > 1.0, commit 850923a) and
nothing was frozen. Rimsha allowed **one** more round with exactly two changes. This file is committed on its own,
before the code exists. Nothing here changes after the numbers are seen.

## 1. Seen before writing

- The committed R3 results (`r3/README.md`, `summary.json`, `per_set_final.csv`).
- One extra look at them: A counted 0 on 19 and 1 on 6 of the 245 primary sets. These 25 sets carry 49 of A's 265
  total absolute error, so the fallback alone can lower the MAE by at most 0.20.
- Not looked at: the R3 grid split by class for curl or leg_raises, and any angle signal of a dev set.

## 2. Data

- The same 245 primary dev sets, counts and traces as R3: `r3/dev_counts_r3.csv` (sha256 `2121936e...c58c`),
  `workdir/research/s11_r3_traces`, `final_b1`. No set is added, dropped or recounted.
- **Never read:** Fit3D s08-s11, locked test v2, the spent Stage 9 test clips.
- Protocol: R3's gated live path (trace -> set tracker -> counter) with the recognised label.

## 3. What changes (everything else in A stays as in R3: buffer 6 s, smooth_frac 0.3)

### 3.1 Per-class prom_frac
- A uses its own prom_frac while the **recognised** set label is `barbell_biceps_curl` or `leg_raises`, and follows
  a relabel from that moment on. All other labels keep 0.25.
- This makes A use the label for these two classes; it is no longer fully label-free.

### 3.2 Short-clip fallback
- **Trigger:** A's total count for the clip, over all its sets, is 0 or 1. A clip in which no set opened counts as 0.
- **Signals:** 9 angles from the world landmarks: left and right elbow (shoulder-elbow-wrist), shoulder
  (hip-shoulder-elbow), hip (shoulder-hip-knee), knee (hip-knee-ankle), and the angle between the two upper arms.
  - A frame is valid for a signal if all its landmarks have visibility >= 0.5.
  - A signal is usable if it is valid in at least half of the clip's frames with a body, and in at least 8 frames.
  - Gaps are filled by linear interpolation on a 30 fps grid, then smoothed with a centred 0.3 s moving average.
- **Main moving joint:** the usable signal with the largest range (95th - 5th percentile). No label is used. If that
  range is below 20 degrees (the lowest `min_prominence` in `reps.yaml`), the fallback counts 0.
- **Count:** peaks with prominence >= fb_prom_frac x range and at least 0.8 s apart (the period floor of A). Maxima
  and minima are counted separately and the larger number is taken, so a clip may start at either end of the movement.
- **Result:** max(A, fallback). The fallback can only add reps.

## 4. Tuning (dev only, one grid, one run)

| parameter | values |
|---|---|
| prom_frac, curl | 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50 |
| prom_frac, leg_raises | 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50 |
| fb_prom_frac | 0.25, 0.35, 0.50 |

- All 147 combinations are scored. Chosen = the lowest MAE over the 245 primary sets.
- Tie-break: higher within ±1; then fewer of the two classes moved away from 0.25; then grid order.
- The choice looks only at the overall MAE, not at the no-class-worse check below.
- All other numbers in section 3 are fixed, not tuned.

## 5. Pass criterion (point estimates; both must hold)

1. **Overall dev MAE <= 1.0** on the 245 primary sets.
2. **No class worse than now:** each of the 10 classes has MAE <= its R3 value (no tolerance):

| class | n | R3 MAE |
|---|---|---|
| barbell_biceps_curl | 72 | 1.4028 |
| chest_fly_machine | 31 | 0.8065 |
| deadlift | 29 | 0.7586 |
| lateral_raise | 12 | 0.8333 |
| leg_raises | 17 | 1.3529 |
| pull_up | 12 | 1.1667 |
| push_up | 9 | 2.0000 |
| squat | 26 | 0.8846 |
| tricep_dips | 13 | 1.0000 |
| tricep_pushdown | 24 | 0.6667 |

- **PASS:** R3b is proposed for freezing. The freeze itself waits for Rimsha's go.
- **FAIL:** reported as a fail. R3b is not adopted, and Rimsha decides.
- **Either way there is no further tuning on these sets:** no second grid, no new value, no changed constant.

## 6. Checks and reporting

- **Before the grid is scored:** with the fallback off and 0.25 for both classes, the new code must give exactly the R3
  count on every set. If it does not, the run stops.
- A coding error (code that does not do what this file says) may be fixed and is then reported. A bad number is not
  a coding error.
- Reported next to the result, not part of the rule:
  - the 95 % CI (bootstrap clustered by creator, 2,000 resamples, seed 0);
  - each change on its own;
  - the fallback's effect on the triggered sets;
  - the MAE when the setting is chosen without the scored creator (leave one cluster out), because the dev MAE is
    tuned on the same sets and is optimistic;
  - the 19 partial-rep sets.
- **Known limits:** `final_b1` was trained on these clips. Every dev clip contains a set, so this run cannot show
  whether the fallback would count false reps on idle video where no set opens.
