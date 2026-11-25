# EfficientGCN-B0, final A2 (OUR FINAL MODEL)

This is the model `recognition_module` ships. Every number below names the file it comes from (paths are
relative to `recognition_module/`). Short names for the sources:

| Key | File(s) |
|---|---|
| [F] | `results/final_a2/README.md`, `run_config_s0.json`, `run_config_s1.json`, `final_runs.log` |
| [S6] | `research_record/stage_6_sgkf_split/tta/README.md` (prediction options on dev) |
| [S7] | `results/stage_7_model_comparison/summary.csv`, `per_class_f1.csv`, `bench.json`, `README.md` |
| [S9] | `results/stage_9_test/summary.csv`, `per_class_f1.csv`, `camera_view_d.csv`, `confusion_efficientgcn_d.csv`, `README.md`, `TEST_PLAN.md` |
| [S10] | `results/stage_10_fit3d/summary.csv` (set `all`), `per_class_f1.csv`, `by_view.csv`, `confusion_all_efficientgcn_d.csv`, `README.md` |
| [S12] | `results/stage_12_recognition_export/cpu_benchmark.json`, `cpu_benchmark.md` |
| [SUM] | `research_record/SUMMARY_research_pipeline.md` |

## 1. What the model is

- **EfficientGCN-B0** (Song et al., TPAMI 2022): a small graph convolution network for skeleton sequences.
  "Graph convolution" means each joint mixes information with the joints it is connected to.
- **Input: skeletons**, not video. 19 body joints from MediaPipe, 3 branches (joint positions, velocities,
  bones), each with x, y, z and a "joint present" mask.
- **Size:** 301,404 parameters per model [S7 `bench.json`]. Two models (seeds 0 and 1) are used together.
  (`[F]` says 307,386: that count also includes 5,982 non-trainable buffers; checked on the checkpoint.)
- **Licence:** code MIT (EfficientGCN by Yi-Fan Song); our weights CC BY-NC-SA 4.0 (see the main README).

## 2. How we ran it

| Item | Value | Source |
|---|---|---|
| Data | A2 = 291 clips of the original dataset + 37 YouTube clips = 328 dev clips, 10 classes | [F], [SUM] |
| Classes | barbell_biceps_curl, chest_fly_machine, deadlift, lateral_raise, leg_raises, pull_up, push_up, squat, tricep_dips, tricep_pushdown | `run_config_s0.json` |
| Split | StratifiedGroupKFold v3: 5 folds grouped by person (`results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json`); 68 test clips held out | [S7] |
| Input | MediaPipe world coordinates, pose index 0, 19 joints, resampled to 30 fps, Savitzky-Golay smoothing, gaps up to 5 frames filled; windows of 60 frames (2 s), stride 15, at most 20 windows per clip per epoch | `run_config_s0.json` |
| Optimiser | SGD with Nesterov momentum 0.9, lr 0.05, weight decay 1e-4 | `configs/3001.yaml` |
| Schedule | cosine, 10 warm-up epochs, **35 epochs**, batch 16 | `configs/3001.yaml`, `run_config_s0.json` |
| Regularisation | dropout 0.25; left/right mirror augmentation (p = 0.5); no other augmentation | `run_config_s0.json`, [S7] |
| Seeds | 0 and 1; last epoch kept (no checkpoint picked on validation) | [F] |
| Final models | trained on **all 328 dev clips** (no validation fold) | [F] |
| Hardware | NVIDIA RTX 3080 Laptop GPU | [F] |
| Train time | 6.9 min (seed 0), 6.4 min (seed 1); 3,295 windows per epoch | [F] `final_runs.log` |

Command (from `results/final_a2/run_final.ps1`):

```
python scripts/train_research.py --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv \
  --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json \
  --skeletons-root data/processed/skeletons_v2_dev_v3 --config configs/3001.yaml \
  --all-dev --seed 0 --out workdir/research/final_a2_s0 --epochs 35 --device cuda:0
```

The dev (cross-validation) numbers come from the 10 fold runs of `research_record/stage_6_sgkf_split/run_sgkf.ps1`
(same settings, one model per fold and seed).

## 3. Option (a) and option (d)

A clip is longer than one 2-second window, so the model scores many windows and we average them.
**Option (a)** takes a window every 15 frames, averages the window scores (logits) of one model, and reports
the mean over the two seeds. **Option (d)** takes a window at *every* frame (stride 1), averages each window
with its left-right mirror image, and then averages the two seed models. Option (d) needs no retraining.
It was adopted on dev in Stage 6 under a rule written before the run (section 6).
Live (in the app) the same rule is applied to the newest window every 0.5 s (`docs/RECOGNITION_API.md`).

## 4. Results

| Evaluation | Macro-F1 [95% CI] | Accuracy | Source |
|---|---|---|---|
| Dev, 5-fold CV, option (a) | 0.916 (mean of 2 seeds) | 0.919 | [S7] |
| **Dev, 5-fold CV, option (d)** | **0.935 [0.905, 0.959]** | 0.936 | [S7] |
| **Test (Stage 9, 68 clips, opened once), option (d)** | **0.891 [0.800, 0.950]** | **0.868** (59/68) | [S9] |
| Test, option (a) | 0.882 | 0.868 | [S9] |
| Fit3D, out of domain (210 clips), option (d) | 0.920 [0.903, 0.935] (5 classes, subject CI) | **0.814** [0.789, 0.838] | [S10] |

"Macro-F1" is the F1 score averaged over classes, so rare classes count as much as common ones.
On Fit3D it is over the 5 classes Fit3D has, so accuracy is the clearer number there [S10 README].

**Per-class F1, option (d)** (`reports/figures/table_per_class_f1.md`, from [S7], [S9], [S10]):

| Class | Dev | Test | Fit3D |
|---|---|---|---|
| barbell_biceps_curl | 0.913 | **0.533** | 1.000 |
| chest_fly_machine | 0.933 | 0.833 | - |
| deadlift | 0.963 | 1.000 | 0.986 |
| lateral_raise | 0.904 | 0.909 | 0.986 |
| leg_raises | 0.950 | 1.000 | - |
| pull_up | 0.920 | 1.000 | - |
| push_up | 0.980 | 1.000 | **0.641** |
| squat | 0.947 | 0.889 | 0.986 |
| tricep_dips | 0.905 | 1.000 | - |
| tricep_pushdown | 0.936 | 0.741 | - |

Test per-class F1 rests on 4 to 12 clips per class, so it is noisy [S9 README].

**Confusion matrices:** `reports/figures/fig_confusion_final_a2_test.png` (test) and
`reports/figures/fig_confusion_final_a2_fit3d.png` (Fit3D).

![Test confusion matrix](../figures/fig_confusion_final_a2_test.png)

**Speed and size**

| Measure | Value | Source |
|---|---|---|
| Parameters | 301,404 per model (2 models) | [S7 `bench.json`] |
| GFLOPs per 60-frame window | 0.243 | [S7 `bench.json`] |
| GPU, whole clip of 150 frames, option (a) / (d) | 13.6 / 174 ms (7 / 364 windows, batched) | [S7 `bench.json`] |
| CPU (i9-11900H), one live update: pre-processing + model (d) | 14.8 + 83.9 ms median | [S12] |
| GPU (RTX 3080), one live update, model (d) | 71.1 ms median (one window, 4 forward passes of batch 1) | [S12] |
| Whole live pipeline on the CPU (MediaPipe + model) | 16.3 frames per second | [S12] |

The GPU numbers differ in kind: Stage 7 scores hundreds of windows in large batches; the live path scores one
window at a time, where call overhead dominates [S12].

## 5. What went wrong

- **Curl vs tricep pushdown.** On test, 7 of the 9 wrong clips are barbell curls predicted as tricep pushdown,
  all filmed side or oblique [S9 README, `confusion_efficientgcn_d.csv`]. The other 2: one chest fly machine ->
  lateral raise, one squat -> chest fly machine. On dev the same pair is the top confusion
  (3 pushdown -> curl, 2 curl -> pushdown; `results/stage_7_model_comparison/confusion_efficientgcn_d.csv`).
- **Side views.** Test accuracy by view: front/back 0.955, oblique 0.880, **side 0.762** [S9 `camera_view_d.csv`].
- **Push-ups seen from behind (Fit3D).** 34 of 70 push-up clips are predicted as tricep_dips and 3 more get no
  prediction (too few frames with a pose) [S10 `confusion_all_efficientgcn_d.csv`]. Front-oblique accuracy is
  0.969, back-oblique 0.667 [S10 `by_view.csv`]. Our training data has few or no push-ups filmed from behind.
- **Dev to test drop:** 0.935 -> 0.891 (-0.045), inside the test CI [S9].

## 6. Verdict

**Adopted. This is the model we ship.** The rules were written down before each run:

- Stage 6, choosing option (d) [S6]: *"Adopt the simplest of b < c < d with pooled macro-F1 >= a + 0.01 =
  0.9257, no class F1 drop > 0.05 vs a, and non-deadlift windows AND non-deadlift clips called deadlift <= 2.0 %;
  otherwise keep a."* Option (d) passed: 0.9351, largest class drop pull_up -0.019, deadlift false positives
  1.45 % of windows and 0.33 % of clips.
- Stage 9, the single test run [S9 `TEST_PLAN.md`]: *"EfficientGCN (d) is the adopted model (Stages 6-8). Its
  test macro-F1 is the headline number. The other 4 arms are reported as comparisons only."*
- No model, option or threshold was changed after the test results were seen [S9 README].

Why it holds up: it ties the best skeleton model on dev and test, it is the smallest (0.30 M parameters), and it
keeps its accuracy on new people and a new studio (Fit3D front-oblique 0.969). See `reports/COMPARISON.md`.
