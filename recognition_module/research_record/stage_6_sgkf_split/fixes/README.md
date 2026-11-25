# Stage 6 fixes for A3's deadlift over-prediction (2026-11-21; validation only, test 9c5a1976 closed)

Follows `../deadlift_diag/`. Three fixes, each tested **alone** on A3 (no combinations):

| arm | change | flag |
|---|---|---|
| qgate | fix 1: quality gate on skeleton frames | `--quality-gate` |
| cap40 | fix 2: at most 40 TRAINING windows per (person, class), evenly spaced; val untouched | `--cap-person-windows 40` (new) |
| wce | fix 3: class-weighted cross-entropy (inverse frequency) | `--imbalance weighted_ce_inv` |

Fix 4 skipped (Rimsha). Everything else as A3 in Stage 6: SGKF folds (`../split_dev_sgkf_v3.json`),
`../manifest_dev_v3.csv`, `data/processed/skeletons_v2_dev_v3`, EfficientGCN-B0, 35 epochs, last epoch,
5 folds x 2 seeds (`run_fixes.ps1`, log `fix_runs.log`; all 30 runs exit 0). CPU smoke test for each arm first.

## Rule (fixed before training, Rimsha 2026-11-20)
A fix passes if, on the 328 shared clips (A2's val clips), vs A2:
pooled macro-F1 (mean of seeds) >= A2 - 0.005 = 0.9107, AND no class F1 drop > 0.05, AND non-deadlift
windows called deadlift <= 2.0 %. Pick the highest shared macro-F1 among passing fixes (simpler on a
tie); none pass -> keep A2.

## Results (shared 328 clips, last epoch, both seeds)

| | A2 | A3 | qgate | cap40 | wce |
|---|---|---|---|---|---|
| macro-F1 (seed mean) | 0.9157 | 0.9118 | 0.9049 | 0.9126 | 0.9151 |
| 95% CI seed 0 | [0.889, 0.950] | | [0.875, 0.939] | [0.860, 0.929] | [0.872, 0.941] |
| 95% CI seed 1 | [0.872, 0.939] | | [0.861, 0.930] | [0.891, 0.953] | [0.886, 0.946] |
| diff vs A2 (paired CI) | | -0.004 [-0.026, +0.021] | -0.011 [-0.033, +0.012] | -0.003 [-0.025, +0.019] | -0.001 [-0.024, +0.022] |
| largest class drop | | deadlift -0.060 | deadlift -0.087 | deadlift -0.062 | deadlift -0.060 |
| non-deadlift windows called deadlift | 1.62 % | 3.01 % | 2.31 % | 4.07 % | 3.03 % |
| deadlift window recall | 90.2 % | 90.5 % | 90.5 % | 91.9 % | 91.3 % |
| rule | | | FAIL (all 3) | FAIL (class, FP) | FAIL (class, FP) |

**Decision: no fix passes -> keep A2.**

Per-class F1 (shared clips; A2 -> qgate / cap40 / wce):

| class | A2 | qgate | cap40 | wce |
|---|---|---|---|---|
| barbell_biceps_curl | 0.913 | 0.886 | 0.931 | 0.902 |
| chest_fly_machine | 0.880 | 0.942 | 0.896 | 0.932 |
| deadlift | 0.919 | 0.832 | 0.857 | 0.860 |
| lateral_raise | 0.889 | 0.933 | 0.932 | 0.934 |
| leg_raises | 0.938 | 0.907 | 0.907 | 0.916 |
| pull_up | 0.939 | 0.920 | 0.929 | 0.931 |
| push_up | 0.965 | 0.984 | 0.985 | 0.970 |
| squat | 0.920 | 0.884 | 0.898 | 0.914 |
| tricep_dips | 0.870 | 0.842 | 0.861 | 0.870 |
| tricep_pushdown | 0.924 | 0.918 | 0.931 | 0.923 |

The 4 broken back-view clips (clip prediction, seed 0 / seed 1):

| clip | A2 | qgate | cap40 | wce |
|---|---|---|---|---|
| dips_3 | deadlift / deadlift | deadlift / deadlift | deadlift / deadlift | deadlift / deadlift |
| dips_4 | push_up / dips | deadlift / deadlift | deadlift / deadlift | deadlift / deadlift |
| pushdown_32 | deadlift / curl | deadlift / deadlift | deadlift / dips | deadlift / deadlift |
| pushdown_33 | deadlift / curl | deadlift / lateral | deadlift / dips | deadlift / deadlift |

## Reading
- None of the three fixes repairs the made-up leg joints, which is the main cause found in the diagnosis.
  The quality gate passes those frames as valid; 70-100 % of their windows are still called deadlift.
- qgate lowers false deadlifts (3.0 -> 2.3 %) but costs deadlift and squat F1.
- cap40 makes false deadlifts worse (4.1 %): it trims lateral raise / squat / push-up people, so deadlift's
  share of training windows rises (10.9 -> 12.3 % in the full pool); dips windows called deadlift 18.4 %.
- wce changes little (equal shared macro-F1, same FP rate as A3).

## Files
- `qgate_vs_a2/`, `cap40_vs_a2/`, `wce_vs_a2/`: `scripts/compare_sgkf.py` output (pooled, per class, confusion, per fold).
- `windows/`: `scripts/eval_fix_windows.py` (CPU, last.pt; DataConfig rebuilt from each run's
  run_config.json and checked against its cache key): per-window predictions per arm,
  `deadlift_fp_summary.csv`, `deadlift_fp_by_true_class.csv`, `target_clips_windows.csv`.
  A2/A3 reproduce the diagnosis (1.62 %, 3.01 %).
