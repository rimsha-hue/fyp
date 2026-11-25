# Stage 2: honest baseline, 10 classes, subject-wise split (validation only)

EfficientGCN-B0 (config 3001: lr 0.05 SGD-Nesterov, wd 1e-4, drop_prob 0.25, cosine, 70 epochs, batch 16,
seed 0) on v2 skeletons, pose[0], no quality gate, body layout V = 19, 30 fps, windows 60 / stride 15
(max 20 per training clip), mirror augmentation 0.5, no imbalance handling. Split:
`../stage_1b_class_subset/split/split.json` (test 9c5a1976... **closed, never read**). `scripts/train_research.py`
at 81f6a1a (+ a log-message fix, no behaviour change).

How to read the numbers:

- Clip score = mean of the window **logits** of the clip; window-level metrics are logged separately.
- Macro-F1 is over the classes present in that val fold (fold 0 val has no lateral_raise).
- **last** = epoch 70, no selection: the headline number. **best** = best val macro-F1 epoch, selected on the
  same val set, so optimistic.
- train_acc is window-level, in training mode (mirror augmentation on), from `train_log.csv`; the gap is
  train_acc minus val top-1 (window level is like-for-like; clip level for reference).
- A val fold has ~60 clips: one clip = 1.6 points. 95% CIs resample subjects.

## Fold 2 (2026-10-28, run by Rimsha)

Checked: the run used fold 2 (`run_config.json` fold = 2; its 61 val clips are exactly split fold 2's val,
none in its train part, none in test). The first log line "val fold 0 has no clips of lateral_raise" came
from a check over all folds; the message now names the fold being run.

| checkpoint | epoch | clip top-1 | clip macro-F1 [95% CI] | window top-1 | window macro-F1 | train acc | gap (window) | gap (clip) |
|---|---|---|---|---|---|---|---|---|
| last | 70 | 0.902 | 0.908 [0.732, 0.978] | 0.866 | 0.853 | 1.000 | 0.134 | 0.098 |
| best (optimistic) | 34 | 0.934 | 0.950 [0.811, 1.000] | 0.881 | 0.856 | 0.999 | 0.117 | 0.064 |

Train accuracy reaches ~1.00 by epoch ~32; val clip top-1 stays at ~0.90-0.93 from epoch 15 to 70 (no
decline); val loss is lowest at epoch 14 (0.51) and drifts up to ~0.65: mild overfitting. Best and last
differ by 2 clips: noise. Per-class F1 (last): see `per_class_f1.csv`; errors are barbell curl vs squat /
tricep pushdown, tricep pushdown vs barbell curl, lateral raise -> tricep pushdown, tricep dips -> push-up.

Per-fold files (no checkpoints): `fold<k>/`. Across folds: `folds.csv`, `summary.json`, `per_class_f1.csv`,
`confusion_summed_{best,last}.csv` (each dev clip appears once). Made by:

    python scripts/summarise_folds.py --runs "workdir/research/baseline_v2_pose0_nogate_f{fold}_run2" \
        --out results/stage_2_baseline_10cls

## All 5 folds (2026-10-28; folds 0, 1, 3, 4 run by Rimsha, same settings)

Checked for every fold: `run_config.json` fold matches; val clips are exactly the split's val fold; no test
clip was predicted; `evaluate_test` false; no test-access log exists. Folds 0/1/3/4 ran at c5a8df6, fold 2
at 81f6a1a (difference = a log message only).

| fold | val clips | last: clip top-1 | last: clip macro-F1 | best epoch | best: clip top-1 | best: clip macro-F1 | last: window top-1 | train acc (last) | gap window (last) | min val-loss epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 57 (no lateral_raise) | 0.930 | 0.919 | 37 | 1.000 | 1.000 | 0.880 | 1.000 | 0.120 | 20 |
| 1 | 56 | 0.875 | 0.832 | 70 | 0.875 | 0.832 | 0.855 | 1.000 | 0.145 | 70 |
| 2 | 61 | 0.902 | 0.908 | 34 | 0.934 | 0.950 | 0.866 | 1.000 | 0.134 | 14 |
| 3 | 59 | 0.949 | 0.961 | 23 | 0.966 | 0.975 | 0.912 | 1.000 | 0.088 | 23 |
| 4 | 58 | 0.897 | 0.911 | 15 | 0.948 | 0.957 | 0.863 | 1.000 | 0.137 | 30 |
| **mean +/- sd** | | **0.910 +/- 0.029** | **0.906 +/- 0.047** | 36 +/- 21 | 0.945 +/- 0.046 | 0.943 +/- 0.065 | 0.875 +/- 0.023 | 1.000 | 0.125 +/- 0.023 | |

**Pooled out-of-fold** (each of the 291 dev clips predicted once by the model that did not train on it;
95% CI resamples subjects), last epoch: top-1 **0.911 [0.862, 0.950]**, macro-F1 **0.919 [0.858, 0.950]**
(best epoch, optimistic: 0.945 / 0.953). Ledger row 5.

Per-class clip F1, last epoch (mean +/- sd over the folds containing the class):

| class | F1 | | class | F1 |
|---|---|---|---|---|
| pull_up | 1.000 +/- 0.000 | | push_up | 0.966 +/- 0.050 |
| deadlift | 0.971 +/- 0.064 | | leg_raises | 0.933 +/- 0.149 |
| tricep_dips | 0.971 +/- 0.064 | | chest_fly_machine | 0.931 +/- 0.096 |
| lateral_raise (4 folds) | 0.952 +/- 0.034 | | barbell_biceps_curl | 0.823 +/- 0.077 |
| | | | tricep_pushdown | 0.821 +/- 0.046 |
| | | | **squat** | **0.700 +/- 0.398** |

Summed confusion, last epoch (rows = true; `confusion_summed_last.csv`): 265 of 291 correct; 26 errors.
**barbell curl <-> tricep pushdown = 12 of 26** (pushdown -> curl 8, curl -> pushdown 4); squat -> chest fly 3,
squat -> leg raises 2; the rest are single clips.

Observations:
- Errors come in blocks of one subject: fold 1 squat F1 = 0 because all 3 val squat clips are one person
  (A210), all predicted chest fly; fold 0 squat_1/_6 (A208) -> leg raises; curl_54/57/60 (A016) -> pushdown.
  This is the 1-ID-per-class val-fold problem flagged in Stage 1b: per-class val numbers are per-person
  numbers.
- Overfitting pattern repeats in every fold: train accuracy 1.00, window-level gap 0.09-0.15, val loss lowest
  at epoch 14-30 in 4 of 5 folds, best-val epoch spread 15-70. Last vs best differ by 0-4 clips per fold.
- Curl vs pushdown: both standing, elbows fixed at the side, forearm moving through a similar arc; the
  skeleton has no wrist/hand orientation or bar/rope information (hands are excluded, V = 19).
- Two misclassified curl clips have many frames without pose (curl_58 47%, curl_41 60%).

## Overfitting ablation plan (proposed, not started)

One change at a time against the 5-fold baseline. The decision metric is the 5-fold mean of last-epoch
clip macro-F1, never the best epoch and never test. A change counts only if the paired per-fold difference
is positive in at least 4 of 5 folds and the mean gain is larger than the fold sd of the differences.
Also watch the train/val gap and val loss. The test set stays closed until the final configuration is
fixed, and is then evaluated once.

| # | change (flag, default = current behaviour) | why | values |
|---|---|---|---|
| A1 | fewer epochs (`--epochs`; the cosine schedule ends at the new length) | val loss is lowest at ~14 and val accuracy is flat after ~15 | 35, then 20 |
| A2 | joint noise + joint dropout augmentation (new flag, train only) | robustness to the partly wrong skeletons (~27% of frames, Stage 3); also part of plan item (b) | Gaussian sigma 0.01-0.02 of body scale; drop 5-10% of joints per frame (set to missing + mask) |
| A3 | small rotation / scale augmentation (new flag) | camera views are unbalanced between folds and test (production: phones at any angle) | rotation about vertical axis +/-15 deg, scale 0.9-1.1 |
| A4 | weight decay (new flag overriding config) | standard regulariser | 5e-4, 1e-3 |
| A5 | model dropout `drop_prob` (new flag overriding config) | already 0.25 | 0.4 |
| A6 | label smoothing (new flag) | less over-confident logits; val loss rising while accuracy flat suggests over-confidence | 0.1 |

Each ablation = 5 folds x ~12 min = ~1 h GPU. After the single changes, combine only those that helped,
re-check on 5 folds, then run the final model once on test.
