# Research pipeline summary (branch `rimsha/research-pipeline`, up to 2026-11-21)

Sources: `results/ledger.csv` / `RESULTS_LEDGER.md`, the stage READMEs under `results/`, and `git log`.
**Every number below is a development (validation) number. The held-out test set (68 clips, hash 9c5a1976)
has never been opened**: no test-access log exists, and no ledger row has eval set = test.

## 1. Starting point: the original EfficientGCN baseline (Ali's setup)

`results/stage_0_original/`, reproduced at commit 75b6086.

- **Model.** EfficientGCN-B0, config 3001, 70 epochs, all 33 MediaPipe points.
- **Classes.** 22 gym exercises.
- **Split.** Video-level 80/20 within each class (`random.Random(1)`): 506 train clips, 124 eval clips. No person IDs.
- **Result.** Top-1 **0.887** [0.831, 0.935], macro-F1 **0.885** [0.800, 0.934].

That result is an upper bound, not an honest score:

- **Leakage.** The split is by video, so the same person (and segments of the same source video) can be in train and eval.
- **Checkpoint chosen on the eval set.** Epoch 67 was kept because it scored best on eval, and there is no separate validation set.
- **Single seed and not deterministic.** One run only, with `cudnn.benchmark` on and unseeded data loaders.
- **Data handling.**
  - 21 clips are silently dropped after the split.
  - Missing frames are filled with zeros, which causes velocity spikes.
  - Clips are padded by repeating the last frame, so the length of the frozen tail can reveal clip length.
  - Several classes have only 1–4 eval clips.

## 2. What happened on the branch, stage by stage

Each experiment changed one thing and had its decision rule written down before it ran. In Stage 2 the
rule was a 5-fold paired comparison. From Stage 5 on, a change had to stay within 0.005 macro-F1 of the
base and no class could drop by more than 0.05. In Stage 6 a limit on deadlift false positives was added.
Macro-F1 is pooled over the validation folds at the last epoch, never at a best epoch picked on validation.

| # | stage (commit) | what changed | result: macro-F1 [95% CI] | verdict |
|---|---|---|---|---|
| 0b | skeletons v2 (735ebb6) | MediaPipe heavy model, 2 poses per frame | missing frames 8.7% → 5.5% (no model run) | adopted |
| 1/1b | people and classes (9defbce, bdd7b5c) | automatic person IDs; 10 of 22 classes picked on data quality only; split by person; test set (68 clips) set aside and closed | no model run | adopted |
| 2 | honest baseline (3497dd4) | 10 classes, 5 folds split by person, new preprocessing (19 body joints, 30 fps, 2-s windows), last epoch, 70 epochs | **0.919** [0.858, 0.950], top-1 0.911, 291 clips | new base |
| 2 | A1 (5f4888c) | 35 epochs instead of 70 | 0.906 [0.832, 0.943] | not worse → base (half the GPU time) |
| 3 | quality gate check (f347580) | blind check of frame filter and person tracking | gate recall 0.08; tracking gave no gain | keep pose[0], gate off |
| 4 | A2 (b2a291a) | + 37 new YouTube training clips | 0.913 [0.836, 0.953] (seed 0); 5-fold mean 0.904 vs 0.884 | adopted → **A2** |
| 4 | balanced sampler (df940e2) | sample classes evenly | not worse, no gain | dropped |
| 5 | rotation ±15° (8f9f08b) | training-only camera-angle augmentation | +0.008, standard deviation across folds 0.040 | not a clear gain → not adopted |
| 5 | joint noise + dropout (2f8d2eb) | training-only noise and dropout on joints | −0.017; curl −0.055 | rejected |
| 4 | A3 (c447fc0) | + 45 Instagram clips (training only, old folds) | −0.000 vs A2 | passed then, re-tested in Stage 6 |
| 6 | new folds (b97f990) | person-grouped, class-balanced folds; new clips also scored on validation (328 shared clips) | A2 **0.916**, A3 0.912; deadlift −0.060 | keep **A2** |
| 6 | deadlift diagnosis (d3f90ec) | why A3 over-predicts deadlift (no training) | back-view clips with the legs out of frame get scored as deadlift | – |
| 6 | fixes 1–3 on A3 (c7e21b8) | quality gate / cap of 40 windows per person / class-weighted loss | 0.905 / 0.913 / 0.915; all fail on class drop or deadlift false positives | rejected |
| 6 | crop re-extraction (fa47be2) | second MediaPipe pass on a person crop | Instagram deadlift jitter −12% (30% needed) | not cleaner, stopped |
| 6 | visibility-aware input (81fbb07) | hide low-visibility legs + random leg dropout in training | A2-based 0.903, A3-based 0.904; dips −0.08 | rejected |
| 6 | **prediction-time option (d)** (872eaa2) | a window at every frame + mirror averaging + average of the 2 seed models (no retraining) | **0.935** [0.905, 0.959], +0.019 [+0.008, +0.033] vs 0.916 | **adopted** |

## 3. Current best: A2 + option (d)

This is development data: 328 clips, 5-fold cross-validation, each clip predicted by the models that did not train on it.

- **Overall.** Macro-F1 **0.935** [0.905, 0.959]; accuracy (top-1) **0.936**; 21 wrong clips out of 328.
- **Deadlift false positives.**
  - 1.45% of non-deadlift windows are called deadlift (A2 alone: 1.62%).
  - 0.33% of non-deadlift clips (A2 alone: 1.00%).
  - 91.1% of deadlift windows are recognised.
- **Per-class F1:**

  | class | F1 |
  |---|---|
  | push-up | 0.980 |
  | deadlift | 0.963 |
  | tricep pushdown | 0.936 |
  | leg raises | 0.950 |
  | squat | 0.947 |
  | chest fly | 0.933 |
  | pull-up | 0.920 |
  | barbell curl | 0.913 |
  | tricep dips | 0.905 |
  | lateral raise | 0.904 |

- **Errors that remain.**
  - tricep dips_3, a back view with the legs out of frame, is still called deadlift.
  - squat_18 and squat_19 are called lateral raise.
  - deadlift_18 is called dips.
  - A few curl and pushdown clips are confused with each other.
- **Cost.** Option (d) needs about 60× the compute per clip of the current method. That suits offline scoring; the live app would need a lighter version, which has not been tested yet.

## 4. Is the gain like-for-like?

**No honest 10-class number exists for Ali's original setup.** The original pipeline (v1 skeletons, zero-filled
frames, 300→150 resampling, 33 points, video-level split) was never re-run on the 10 classes with a person-wise
split and the last epoch. Its only number, **0.885**, is for 22 classes with leakage and a checkpoint chosen on
the eval set, so it cannot be set next to 0.935.

The comparisons that do hold:

| comparison | macro-F1 | same clips and folds as 0.935? |
|---|---|---|
| A2, single model, current prediction | 0.916 | **yes**: gain from (d) = **+0.019** [+0.008, +0.033] |
| Stage 2 honest baseline (first 10-class person-wise number) | 0.919 [0.858, 0.950] | no: 291 clips, older folds, already uses the new preprocessing |
| Ali's original (22 classes, leaky, checkpoint picked on eval) | 0.885 [0.800, 0.934] | no |

Across stages 2–6 the single-model development score stayed at about 0.91–0.92 while the evaluation became
stricter (person-wise folds, two seeds, more validation clips). The only measured improvement on the same clips is
option (d), at +0.019.

**Not done yet:** the final model trained on all development clips and the single test-set evaluation.
Until that runs, there is no test score to report.
