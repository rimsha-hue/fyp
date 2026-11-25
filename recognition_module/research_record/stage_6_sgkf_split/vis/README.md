# Stage 6 visibility-aware input on A2 and A3 (2026-11-21; validation only, test 9c5a1976 closed)

One change, tested on both A2 (no Instagram, 328 clips) and A3 (all 373 dev clips):

| part | what | where |
|---|---|---|
| (a) | lower-body joints (hips, knees, ankles, heels, feet, and mid_hip through the hips) with MediaPipe visibility < 0.5 are hidden: set to 0 and masked in the joint / velocity / bone inputs. Train AND val, same rule. **Upper-body joints are never hidden.** | `--vis-threshold 0.5` (`DataConfig.vis_threshold`, `vis_scope="lower"`) |
| (b) | training only: for windows of curl, pushdown, lateral raise, chest fly, dips, pull-up, with p = 0.3 zero and mask all 11 lower-body joints for the whole window (and every velocity / bone that uses one) | `--lower-drop-p 0.3` (`AugConfig.lower_drop_p`) |

Arms: `a2vis` (A2 split + change), `a3vis` (A3 split + change). Everything else as Stage 6: SGKF folds,
`../manifest_dev_v3.csv`, original (not cropped) skeletons `data/processed/skeletons_v2_dev_v3`, world coords,
pose[0], quality gate off, EfficientGCN-B0, 35 epochs, last epoch, 5 folds x 2 seeds (`run_vis.ps1`, log
`vis_runs.log`; all 20 runs exit 0). Smoke test on fold 2 of both splits first.

Hiding is applied after normalisation (centre and torso scale are unchanged). A hidden hip also hides mid_hip
and therefore the mid_shoulder torso bone (its parent is mid_hip). The off setting keeps the old cache key
(`b2061fd1bf37`), so all earlier runs are unaffected. Tests: `tests/test_visibility.py` (8 tests, incl.
"upper body never hidden" on a real `build_clip`).

## % of joint-frames hidden by (a), before training (373 dev clips, 19 body joints, 30-fps frames)

| class | clips | all joints % | lower body % | upper body % |
|---|---|---|---|---|
| barbell_biceps_curl | 53 | 29.2 | 50.5 | 0.0 |
| chest_fly_machine | 23 | 23.8 | 41.1 | 0.0 |
| deadlift | 42 | 12.2 | 21.1 | 0.0 |
| lateral_raise | 44 | 30.2 | 52.2 | 0.0 |
| leg_raises | 20 | 13.3 | 23.0 | 0.0 |
| pull_up | 24 | 23.6 | 40.8 | 0.0 |
| push_up | 49 | 27.1 | 46.8 | 0.0 |
| squat | 50 | 14.0 | 24.2 | 0.0 |
| tricep_dips | 21 | 24.4 | 42.2 | 0.0 |
| tricep_pushdown | 47 | 35.2 | 60.8 | 0.0 |
| **all** | 373 | 22.1 | 38.2 | 0.0 |

By source: Instagram 11.9 %, YouTube 17.9 %, dev 27.8 %. Target clips (all / lower): dips_3 38.4 / 66.2,
dips_4 33.9 / 58.6, pushdown_32 42.0 / 72.6, pushdown_33 41.5 / 71.7.

## Rule (fixed before training, Rimsha 2026-11-21)
Adopt an arm if, vs A2 on the 328 shared clips: pooled macro-F1 (mean of seeds) >= 0.9107, AND no class F1
drop > 0.05, AND non-deadlift windows called deadlift <= 2.0 %. Both pass -> higher macro-F1 (A2-based on a
tie); none -> keep A2.

## Results (shared 328 clips, last epoch, both seeds)

| | A2 | A3 | a2vis | a3vis |
|---|---|---|---|---|
| macro-F1 (seed mean) | 0.9157 | 0.9118 | 0.9029 | 0.9043 |
| 95% CI seed 0 | [0.889, 0.950] | | [0.864, 0.937] | [0.878, 0.941] |
| 95% CI seed 1 | [0.872, 0.939] | | [0.864, 0.932] | [0.858, 0.926] |
| diff vs A2 (paired CI) | | -0.004 [-0.026, +0.021] | -0.013 [-0.039, +0.010] | -0.012 [-0.037, +0.013] |
| largest class drop | | deadlift -0.060 | tricep_dips -0.080 | tricep_dips -0.089 |
| non-deadlift windows called deadlift | 1.62 % | 3.01 % | 2.44 % | 3.22 % |
| deadlift window recall | 90.2 % | 90.5 % | 87.0 % | 92.7 % |
| rule | | | FAIL (all 3) | FAIL (all 3) |

a3vis on all of its own 373 val clips: 0.9135. Train-val window gap: A2 0.129, a2vis 0.160, a3vis 0.133.

**Decision: neither arm passes -> keep A2.**

Per-class F1 (shared clips):

| class | A2 | a2vis | a3vis |
|---|---|---|---|
| barbell_biceps_curl | 0.913 | 0.904 | 0.896 |
| chest_fly_machine | 0.880 | 0.967 | 0.955 |
| deadlift | 0.919 | 0.875 | 0.845 |
| lateral_raise | 0.889 | 0.950 | 0.952 |
| leg_raises | 0.938 | 0.865 | 0.889 |
| pull_up | 0.939 | 0.912 | 0.960 |
| push_up | 0.965 | 0.955 | 0.980 |
| squat | 0.920 | 0.869 | 0.867 |
| tricep_dips | 0.870 | 0.791 | 0.781 |
| tricep_pushdown | 0.924 | 0.941 | 0.919 |

% of windows called deadlift, by true class (shared clips, both seeds):

| true class | A2 | A3 | a2vis | a3vis |
|---|---|---|---|---|
| barbell_biceps_curl | 1.2 | 4.5 | 0.6 | 6.1 |
| squat | 1.4 | 2.8 | 3.0 | 1.8 |
| tricep_dips | 7.3 | 12.4 | 11.1 | 13.8 |
| tricep_pushdown | 0.3 | 1.1 | 0.5 | 1.1 |
| others | <= 0.8 | <= 0.7 | <= 0.8 | <= 1.0 |

## The 4 broken back-view clips (clip prediction s0 / s1; % windows called deadlift s0 / s1)

| clip | A2 | a2vis | a3vis |
|---|---|---|---|
| dips_3 | deadlift / deadlift (77 / 100) | **dips** / deadlift (43 / 53) | deadlift / deadlift (100 / 97) |
| dips_4 | push_up / dips (0 / 0) | **dips / dips** (10 / 10) | deadlift / deadlift (100 / 100) |
| pushdown_32 | deadlift / curl (67 / 0) | curl / deadlift (0 / 67) | deadlift / deadlift (100 / 100) |
| pushdown_33 | deadlift / curl (50 / 0) | deadlift / deadlift (50 / 100) | deadlift / deadlift (100 / 100) |

A3 (no change) had all four as deadlift in both seeds.

## Reading
- Hiding low-visibility legs does not stop A3 calling the back-view dips / pushdown clips deadlift: a3vis
  still gives all 4 clips deadlift in both seeds, at 97-100 % of windows. With the legs hidden, the model
  still reads the remaining upper-body pattern of these clips as deadlift.
- On A2 the change helps the target clips a little (dips_3 seed 0 fixed, dips_4 fixed in both seeds) but costs
  elsewhere: leg_raises -0.074 (6 leg_raises -> squat errors that A2 does not make), squat -0.051, dips -0.080
  (more dips -> push_up), deadlift -0.044, and the deadlift FP rate rises to 2.44 %.
- Gains are in chest fly (+0.07 to +0.09) and lateral raise (+0.06), classes where the hidden legs were noise.
- Both arms fail every part of the rule; the paired CIs include 0, so the overall drop is not clear either way,
  but the per-class drops and the FP rate are outside the limits.

## Files
- `run_vis.ps1`, `vis_runs.log`: the 20 runs.
- `a2vis_vs_a2/`, `a3vis_vs_a2/`: `scripts/compare_sgkf.py` output (pooled, CIs, per class, confusion, predictions).
- `windows/`: `scripts/eval_fix_windows.py` output (window-level deadlift FP, target clips).
