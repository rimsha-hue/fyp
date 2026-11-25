# Stage 5: augmentation against A2 (validation only, test set closed)

Base: **A2** = A1 + new data v2, no sampler (ledger row 7; runs `workdir/research/s4v2_new_s{seed}_f{fold}`,
91a5f31). One change per experiment, 5 folds x 2 seeds, 35 epochs. Decision rule unchanged: last-epoch clip
macro-F1, seed mean per fold; GAIN = better in >= 4/5 folds and mean diff > sd of the diffs; NOT WORSE if not
worse by the same rule. Outputs from `scripts/compare_arms.py`.

## rot15: `--rotate-deg 15` (2026-11-11, 31658ac)

Random rotation about the vertical axis, uniform in +/- 15 deg (world coordinates, so it acts like a small
camera-angle change), applied to joints, velocity and bones of training windows only, after the mirror. No
scale. 15 deg was fixed in the earlier plan (plan-A3), not tuned. Runs `workdir/research/s5_rot15_s{seed}_f{fold}`;
CPU smoke test (fold 2, 3 steps) passed first. Results: `rot15_vs_A2/`.

| fold | A2 | A2 + rot15 | diff |
|---|---|---|---|
| 0 | 0.9347 | 0.9375 | +0.0027 |
| 1 | 0.8409 | 0.7849 | -0.0560 |
| 2 | 0.9215 | 0.9536 | +0.0322 |
| 3 | 0.9007 | 0.9493 | +0.0486 |
| 4 | 0.9220 | 0.9328 | +0.0108 |
| mean +/- sd | 0.9040 +/- 0.0373 | 0.9116 +/- 0.0714 | +0.0077 (sd 0.0399) |

**Verdict: NOT WORSE (no clear gain)** - better in 4/5 folds, but the mean gain is below the sd (fold 1 loses
0.056). Seed sd per fold (mean) 0.032, about the size of the effect.

- Fold 1 loss: tricep dips_4 becomes wrong in both seeds (-> push_up / leg_raises) and squat_17 in seed 0;
  fold 1 has only 2 dips and 3 squat val clips, so one clip moves the class F1 a lot (dips 0.80 -> 0.45).
- Clip errors over all 10 runs: A2 50, rot15 42 (of 582 clip predictions).

Per-class F1 (mean over folds x seeds): deadlift 0.897 -> 0.953, chest fly 0.924 -> 0.960, pull_up 0.919 ->
0.944, curl 0.860 -> 0.882, leg_raises 0.900 -> 0.904, squat 0.816 -> 0.818; tricep_dips 0.899 -> 0.856,
lateral_raise 0.940 -> 0.927, push_up 0.982 -> 0.972, pushdown 0.903 -> 0.898.

deadlift -> tricep_dips val errors (summed over seeds): A2 4 (folds 2 and 3) -> rot15 **0**. The reverse
(tricep dips_3 -> deadlift, fold 1) stays in both arms.

Train/val gap (window, mean of 10 runs): train acc 0.999 in both; val window top-1 0.879 -> 0.887; gap 0.120
-> 0.112. Rotation narrows the gap only slightly; training accuracy is still ~1.0.

## noise02_drop05: `--joint-noise 0.02 --joint-drop 0.05` (2026-11-20)

Gaussian noise (sd 0.02) on present joints, then each joint dropped (masked) with p = 0.05; velocity and bones
recomputed; training windows only, before the mirror. Everything else as A2 (v2 extra clips, no v3; same folds,
seeds, 35 epochs, GPU). A2 runs reused (only a comment line changed in `train_research.py` since 91a5f31). CPU
smoke test first (fold 2: 230 + 37 extra clips, 2,776 windows = A2). Launcher `run_noise02_drop05.ps1`, log
`noise02_drop05_runs.log` (10/10 exit 0). Results: `noise02_drop05_vs_A2/`.

**Decision rule fixed before the runs (Rimsha):** adopt only if mean macro-F1 >= A2 - 0.005 AND the train-val
gap is smaller AND no class drops by > 0.05 F1; otherwise keep A2.

| fold | A2 | A2 + noise/drop | diff |
|---|---|---|---|
| 0 | 0.9347 | 0.9255 | -0.0093 |
| 1 | 0.8409 | 0.8230 | -0.0179 |
| 2 | 0.9215 | 0.8746 | -0.0469 |
| 3 | 0.9007 | 0.9299 | +0.0292 |
| 4 | 0.9220 | 0.8834 | -0.0386 |
| mean +/- sd | 0.9040 +/- 0.0373 | 0.8873 +/- 0.0435 | -0.0167 (sd 0.0298) |

| criterion | needed | result | pass |
|---|---|---|---|
| mean macro-F1 | >= 0.8990 | 0.8873 | no |
| train-val gap (window, mean of 10 runs) | < 0.120 | 0.127 (train 0.999, val 0.879 -> 0.873) | no |
| largest class drop | <= 0.05 | curl -0.055 (pushdown -0.050) | no |

**Decision: keep A2** (all three criteria fail). Stage 5 rule for reference: worse in 4/5 folds, but the mean
loss is below the sd -> "NOT WORSE (no clear gain)". Seed sd per fold (mean) 0.036.

Per-class F1 (mean over folds x seeds), A2 -> noise/drop: curl 0.860 -> 0.806, pushdown 0.903 -> 0.853, chest
fly 0.924 -> 0.899, lateral 0.940 -> 0.915, leg_raises 0.900 -> 0.877, squat 0.816 -> 0.799, push_up 0.982 ->
0.971, dips 0.899 -> 0.890; up: deadlift 0.897 -> 0.917, pull_up 0.919 -> 0.944.

Confusion (summed over 10 runs): clip errors 50 -> 60. Main change pushdown -> curl 6 -> 13; also curl -> squat
0 -> 4, deadlift -> push_up 0 -> 2. Fewer: curl -> pushdown 7 -> 6, leg_raises -> squat 3 -> 2. deadlift ->
tricep_dips unchanged (4 -> 4; rot15 removed all 4).

Reading: noise + drop does not regularise this model; training accuracy stays ~1.0 and the val window accuracy
drops a little, so the gap widens. The extra noise mostly blurs the small arm-angle differences between curl and
pushdown.
