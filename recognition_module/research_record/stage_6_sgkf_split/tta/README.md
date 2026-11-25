# Stage 6 prediction-time options on A2 (2026-11-21; no retraining; validation only, test 9c5a1976 closed)

The existing A2 runs (`workdir/research/s6_sgkf_a2_s{0,1}_f{0-4}`, last.pt, SGKF folds, 328 val clips) scored four
ways. Only how window logits become a clip prediction changes; the models are untouched.

| option | windows per clip | mirror TTA | models |
|---|---|---|---|
| a, current | stride 15 (4,607 windows per seed) | no | each seed on its own |
| b | stride 1, a window at every frame (62,695 per seed) | no | each seed on its own |
| c | stride 1 | mean of window + its left/right mirror (exactly the training mirror) | each seed on its own |
| d | stride 1 | yes | logits averaged over the seed-0 and seed-1 model of the same fold |

Clip score = mean of window logits in every option (logits, not probabilities, as before).
Note: validation already used every stride-15 window (the 20-window cap is training only), so "average all windows"
was taken as stride 1 (agreed with Rimsha before running).

Script `scripts/eval_tta.py` (inference on cuda:0; window logits cached in `workdir/research/tta_a2/`).
Option a reproduces every run's `predictions_val_last.csv` exactly (asserted for all 10 runs).

## Rule (fixed before running, Rimsha 2026-11-21)
Adopt the simplest of b < c < d with pooled macro-F1 >= a + 0.01 = 0.9257, no class F1 drop > 0.05 vs a, and
non-deadlift windows AND non-deadlift clips called deadlift <= 2.0 %; otherwise keep a.

## Results (328 shared clips; a-c mean of 2 seeds, d one ensemble)

| | a | b | c | d |
|---|---|---|---|---|
| macro-F1 | 0.9157 | 0.9215 | 0.9230 | **0.9351** |
| seed 0 (95% CI) | 0.9224 [0.887, 0.949] | 0.9303 [0.896, 0.955] | 0.9206 [0.886, 0.946] | ensemble 0.9351 [0.905, 0.959] |
| seed 1 (95% CI) | 0.9091 [0.873, 0.938] | 0.9126 [0.877, 0.941] | 0.9254 [0.893, 0.951] | |
| diff vs a (paired bootstrap 95% CI) | | +0.006 [+0.000, +0.013] | +0.007 [-0.003, +0.018] | +0.019 [+0.008, +0.033] |
| top-1 | 0.919 | 0.924 | 0.925 | 0.936 |
| largest class drop vs a | | pushdown -0.010 | pull_up -0.028 | pull_up -0.019 |
| non-deadlift windows called deadlift | 1.62 % | 1.64 % | 1.68 % | 1.45 % |
| non-deadlift clips called deadlift | 1.00 % | 0.66 % | 0.66 % | 0.33 % |
| deadlift window recall | 90.2 % | 89.4 % | 89.8 % | 91.1 % |
| clip errors | 53 (of 656) | 50 | 49 | 21 (of 328) |
| rule | | FAIL (macro-F1) | FAIL (macro-F1) | **PASS** |

**Decision: adopt d (every window + mirror TTA + 2-seed ensemble).**

CIs: bootstrap over clips (1000 resamples, seed 0); paired difference uses the same resamples for both options
(mean of seeds for a-c). Per-seed CIs for a differ slightly from `../a2vis_vs_a2` because the clip order fed to
the bootstrap differs; the point values are identical.

Per-class F1 (`per_class_f1.csv`):

| class | a | b | c | d |
|---|---|---|---|---|
| barbell_biceps_curl | 0.913 | 0.918 | 0.911 | 0.913 |
| chest_fly_machine | 0.880 | 0.892 | 0.913 | 0.933 |
| deadlift | 0.919 | 0.936 | 0.946 | 0.963 |
| lateral_raise | 0.889 | 0.889 | 0.897 | 0.904 |
| leg_raises | 0.938 | 0.938 | 0.950 | 0.950 |
| pull_up | 0.939 | 0.949 | 0.911 | 0.920 |
| push_up | 0.965 | 0.975 | 0.975 | 0.980 |
| squat | 0.920 | 0.920 | 0.920 | 0.947 |
| tricep_dips | 0.870 | 0.884 | 0.882 | 0.905 |
| tricep_pushdown | 0.924 | 0.914 | 0.926 | 0.936 |

Confusion matrix of d (rows true, columns predicted; a-c in `confusion_{a,b,c}.csv`, summed over 2 seeds):

| true \ pred | curl | fly | DL | lat | legR | pull | push | squat | dips | pushd |
|---|---|---|---|---|---|---|---|---|---|---|
| barbell_biceps_curl | 47 | | | 1 | | 2 | | | 1 | 2 |
| chest_fly_machine | | 21 | | 1 | | | | 1 | | |
| deadlift | | | 26 | | | | | | 1 | |
| lateral_raise | | 1 | | 33 | | | | | | 1 |
| leg_raises | | | | | 19 | 1 | | | | |
| pull_up | | | | | 1 | 23 | | | | |
| push_up | | | | 1 | | | 48 | | | |
| squat | | | | 2 | | | | 27 | | |
| tricep_dips | | | 1 | | | | 1 | | 19 | |
| tricep_pushdown | 3 | | | | | | | | | 44 |

## The 12 deadlift error clips (prediction, % of windows called deadlift; `error_clips.csv`)

| clip | a s0 / s1 | b s0 / s1 | c s0 / s1 | d |
|---|---|---|---|---|
| curl_41 | DL 67 / DL 67 | pushdown 36 / pushdown 25 | pushdown 31 / pushdown 36 | pushdown 31 |
| new_curl_db_side_01 | curl 0 / curl 0 | curl / curl | curl / pull_up | curl 0 |
| squat_18 | lateral 0 / lateral 20 | lateral / lateral | lateral / lateral | lateral 0 |
| squat_19 | lateral 11 / lateral 0 | lateral / lateral | lateral / lateral | lateral 0 |
| dips_3 | DL 77 / DL 100 | DL 78 / DL 100 | DL 70 / DL 100 | **DL 90** |
| dips_4 | push_up 0 / dips 0 | push_up / dips | push_up / dips | dips 0 |
| pushdown_32 | DL 67 / curl 0 | DL 62 / curl 0 | DL 62 / curl 0 | curl 27 |
| pushdown_33 | DL 50 / curl 0 | DL 57 / curl 0 | DL 93 / curl 0 | curl 0 |
| deadlift_15 | DL / DL | DL / DL | DL / DL | DL |
| deadlift_16 | DL / dips 40 | DL / dips 36 | DL / DL 48 | DL 100 |
| deadlift_18 | dips 50 / dips 0 | dips / dips | dips / dips | dips 13 |
| deadlift_24 | DL / DL | DL / DL | DL / DL | DL 80 |

Under d, 5 of the 12 are right (new_curl_db_side_01, dips_4, deadlift_15/16/24) and 7 are still wrong:
dips_3 (deadlift), curl_41 (pushdown), pushdown_32/33 (curl), squat_18/19 (lateral raise), deadlift_18 (dips).
Only dips_3 is still a false deadlift, and only deadlift_18 is still a missed deadlift.

## Reading
- Denser windows (b) and mirror TTA (c) each add < 0.01 and do not pass alone. Most of d's gain comes from
  averaging the two seed models (+0.012 over c).
- d compares one 2-model ensemble against the mean of two single models; part of the gain is the usual
  ensemble effect, not a property of one model.
- Cost: d runs 2 models x 2 (mirror) x ~15x the windows = about 60x the current per-clip inference. Fine
  offline; for live use the stride and mirror can be relaxed, but that combination was not tested here.
- Nothing about the models or data changed; dips_3 (back view) is still the one hard false deadlift.

## Files
`summary.csv` / `summary.json` (all numbers + rule), `per_class_f1.csv`, `confusion_{a,b,c,d}.csv`,
`predictions_clips.csv` (every clip prediction, every option and seed), `error_clips.csv`.
