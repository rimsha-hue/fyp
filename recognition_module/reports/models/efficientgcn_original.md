# EfficientGCN, original setup (Ali Haider's pipeline, retrained on our 10-class folds)

Sources (paths relative to `recognition_module/`):

| Key | File(s) |
|---|---|
| [F] | `results/final_original/README.md`, `run_config_s0.json`, `final_runs.log` |
| [S7] | `results/stage_7_model_comparison/README.md`, `summary.csv`, `per_class_f1.csv`, `bench.json`, `confusion_original_d.csv` |
| [S9] | `results/stage_9_test/summary.csv`, `per_class_f1.csv`, `camera_view_d.csv`, `confusion_original_d.csv`, `README.md`, `TEST_PLAN.md` |
| [S10] | `results/stage_10_fit3d/summary.csv` (set `all`), `per_class_f1.csv`, `by_view.csv`, `confusion_all_original_d.csv`, `README.md` |

## 1. What the model is

- The same network family (EfficientGCN-B0, config 3001) but with **Ali Haider's original data pipeline**,
  which came before the research pipeline. It classifies a **whole clip at once**, not 2-second windows.
- **Input: skeletons.** All 33 MediaPipe joints in Ali's relative coordinates (origin at the mid-hip, divided
  by torso length); the whole clip is resampled to 300 and then 150 frames; joint, velocity and bone
  branches with 6 channels each; Ali's `gym-xsub` graph [S7 README].
- **Size:** 351,000 parameters; 1.178 GFLOPs per input [S7 `bench.json`].
- **Licence:** code MIT (EfficientGCN, Yi-Fan Song; pipeline by Ali Haider); our weights CC BY-NC-SA 4.0.

## 2. How we ran it

| Item | Value | Source |
|---|---|---|
| Data, classes, split | same as every arm: 328 A2 dev clips (291 + 37 YouTube), 10 classes, 5 person-grouped folds; 68 test clips held out | [S7] |
| Optimiser and schedule | Ali's config 3001: SGD lr 0.05, batch 8, **70 epochs**, cosine with 10 warm-up epochs, stepped every iteration | [S7 README], `run_config_s0.json` |
| Augmentation | none (no windows, no mirror augmentation) | [S7 README] |
| Low-pose filter | Ali's rule (pose in < 30 % of frames) on training clips: dropped 0 clips | [S7 README], [F] |
| Seeds | 0 and 1, last epoch kept | [F] |
| Hardware, time | RTX 3080 Laptop GPU; 4.6 and 4.5 min | [F] `final_runs.log` |

Command (from `scripts/run_final_arms.ps1`): `python scripts/train_original_sgkf.py train --all-dev --seed 0 --device cuda:0`
(after `python scripts/train_original_sgkf.py prepare`). Dev runs: `results/stage_7_model_comparison/run_models.ps1`.

## 3. Option (a) and option (d)

For the window models, **option (a)** averages windows taken every 15 frames, and **option (d)** averages a window
at every frame, its mirror image and both seed models. This arm has no windows, so here (a) is one input per clip
(mean of the two seeds' results) and (d) averages the plain and the mirrored clip over both seed models [S7 README].

## 4. Results

| Evaluation | Macro-F1 [95% CI] | Accuracy | Source |
|---|---|---|---|
| Dev, option (a) | 0.901 | 0.901 | [S7] |
| **Dev, option (d)** | **0.924 [0.888, 0.952]** | 0.927 | [S7] |
| Test, option (a) | 0.823 | 0.816 | [S9] |
| **Test, option (d)** | **0.908 [0.834, 0.958]** | 0.882 | [S9] |
| Test (d) minus EfficientGCN A2 (d), paired | +0.017 [-0.030, +0.080] | | [S9] |
| **Fit3D (d)** | 0.923 [0.900, 0.944] (5 classes) | **0.857** [0.816, 0.897] | [S10] |

**Per-class F1, option (d)** (`reports/figures/table_per_class_f1.md`):

| Class | Dev | Test | Fit3D |
|---|---|---|---|
| barbell_biceps_curl | 0.944 | 0.533 | 0.959 |
| chest_fly_machine | 0.939 | 1.000 | - |
| deadlift | 0.943 | 1.000 | **0.814** |
| lateral_raise | 0.932 | 1.000 | 1.000 |
| leg_raises | 0.947 | 1.000 | - |
| pull_up | 0.885 | 0.923 | - |
| push_up | 0.949 | 0.960 | **0.843** |
| squat | 0.885 | 0.889 | 1.000 |
| tricep_dips | 0.900 | 1.000 | - |
| tricep_pushdown | 0.913 | 0.769 | - |

Confusion matrices: `results/stage_9_test/confusion_original_d.csv`, `results/stage_10_fit3d/confusion_all_original_d.csv`.

**Speed and size** [S7 `bench.json`]: 351,000 parameters; 1.178 GFLOPs per input (150 frames x 33 joints);
GPU 16.9 ms (a) / 29.5 ms (d) per clip. It is the cheapest arm per clip because it needs one input instead of
91 windows, but each input costs almost as much as ST-GCN.

## 5. What went wrong

- **Test:** 8 wrong clips; 6 are barbell curls predicted as tricep pushdown [S9 `confusion_original_d.csv`].
  Side-view accuracy 0.762, like the other skeleton models [S9 `camera_view_d.csv`].
- **Fit3D:** best on push-ups filmed from behind (back-oblique 0.69 vs 0.00 for the window models), but
  11 of 35 deadlifts go to tricep_dips and back-oblique deadlift accuracy is 0.31 [S10 README].
- **Not usable live:** it needs the whole clip, so it cannot give a label every 0.5 s [S7 README].

## 6. Verdict

**Comparison only; not shipped.** The rule fixed before the test run [S9 `TEST_PLAN.md`]: *"EfficientGCN (d) is
the adopted model (Stages 6-8). Its test macro-F1 is the headline number. The other 4 arms are reported as
comparisons only."*

Against EfficientGCN A2 (d) it is **level everywhere**: dev -0.011 [-0.049, +0.023] [S7], test +0.017
[-0.030, +0.080] [S9], Fit3D macro-F1 +0.004 [-0.017, +0.032] [S10]. All CIs include 0. Its Fit3D accuracy is the
highest (0.857), but it cannot run as a live, per-window recognizer, which the app needs.
