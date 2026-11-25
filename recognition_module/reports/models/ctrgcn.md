# CTR-GCN (comparison model)

Sources (paths relative to `recognition_module/`):

| Key | File(s) |
|---|---|
| [F] | `results/final_ctrgcn/README.md`, `run_config_s0.json`, `final_runs.log` |
| [S7] | `results/stage_7_model_comparison/README.md`, `summary.csv`, `per_class_f1.csv`, `bench.json`, `confusion_ctrgcn_d.csv` |
| [S9] | `results/stage_9_test/summary.csv`, `per_class_f1.csv`, `camera_view_d.csv`, `confusion_ctrgcn_d.csv`, `TEST_PLAN.md` |
| [S10] | `results/stage_10_fit3d/summary.csv` (set `all`), `per_class_f1.csv`, `by_view.csv`, `confusion_all_ctrgcn_d.csv` |

## 1. What the model is

- **CTR-GCN** (Chen et al., "Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action
  Recognition", ICCV 2021). It learns a separate joint-to-joint graph for each group of channels.
- **Input: skeletons.** The same 19 joints, 60-frame windows and mirror augmentation as EfficientGCN, given as
  one 9-channel stream (joint, velocity and bone x, y, z). It has no mask input; missing joints are zero [S7 README].
- Ported from the authors' code in `src/research/models/ctrgcn.py`.
- **Size:** 1,427,768 parameters; 0.67 GFLOPs per window [S7 `bench.json`].
- **Licence:** the port is **CC BY-NC 4.0 (non-commercial only)**; these weights are CC BY-NC-SA 4.0 like all our
  weights, and CTR-GCN's non-commercial terms apply to them too.

## 2. How we ran it

| Item | Value | Source |
|---|---|---|
| Data, classes, split, input | as EfficientGCN A2: 328 dev clips, 10 classes, 5 person-grouped folds, 19 joints, 30 fps, 60-frame windows | [S7] |
| Recipe | authors' NW-UCLA config: SGD Nesterov, lr 0.1, batch 16, **65 epochs**, lr x0.1 at epoch 50, 5 warm-up epochs, weight decay 1e-4, dropout 0 | [S7 README], `run_config_s0.json` (`recipe`) |
| Tuning | none on our folds | [S7 README] |
| Seeds | 0 and 1, last epoch kept | [F] |
| Hardware, time | RTX 3080 Laptop GPU; 55.9 and 65.0 min | [F] `final_runs.log` |

Command (from `scripts/run_final_arms.ps1`):
`python scripts/train_research.py --model ctrgcn --epochs 65 --batch 16 --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json --skeletons-root data/processed/skeletons_v2_dev_v3 --all-dev --seed 0 --device cuda:0`.
Dev runs: `results/stage_7_model_comparison/run_models.ps1`.

## 3. Option (a) and option (d)

**Option (a)** averages the logits of windows taken every 15 frames, per seed model (mean of the two seeds).
**Option (d)** uses a window at every frame, averages each window with its left-right mirror, then averages the
two seed models. Same definitions for every model [S7 README].

## 4. Results

| Evaluation | Macro-F1 [95% CI] | Accuracy | Source |
|---|---|---|---|
| Dev, option (a) | 0.928 | 0.928 | [S7] |
| **Dev, option (d)** | **0.933 [0.902, 0.958]** | 0.936 | [S7] |
| Dev (d) minus EfficientGCN A2 (d), paired | -0.002 [-0.024, +0.020] | | [S7] |
| Test, option (a) | 0.881 | 0.875 | [S9] |
| **Test, option (d)** | **0.878 [0.779, 0.944]** | 0.868 | [S9] |
| Test (d) minus EfficientGCN A2 (d), paired | -0.013 [-0.085, +0.052] | | [S9] |
| **Fit3D (d)** | 0.917 [0.896, 0.931] (5 classes) | **0.810** [0.783, 0.829] | [S10] |

**Per-class F1, option (d)** (`reports/figures/table_per_class_f1.md`):

| Class | Dev | Test | Fit3D |
|---|---|---|---|
| barbell_biceps_curl | 0.931 | 0.706 | 1.000 |
| chest_fly_machine | 0.889 | 0.800 | - |
| deadlift | 0.889 | 1.000 | 0.986 |
| lateral_raise | 0.944 | 0.833 | 1.000 |
| leg_raises | 0.974 | 1.000 | - |
| pull_up | 0.980 | 1.000 | - |
| push_up | 0.980 | 1.000 | 0.600 |
| squat | 0.912 | 0.889 | 1.000 |
| tricep_dips | 0.894 | 0.800 | - |
| tricep_pushdown | 0.936 | 0.750 | - |

**Speed and size** [S7 `bench.json`]: 1.43 M parameters (4.7x EfficientGCN), 0.67 GFLOPs per window (2.8x);
GPU 33.8 ms (a) / 520 ms (d) per 150-frame clip (2.5x / 3x slower than EfficientGCN).

## 5. What went wrong

- **Test:** 9 wrong clips; 5 curls -> tricep pushdown, 2 chest fly machine -> lateral raise [S9 `confusion_ctrgcn_d.csv`].
  It is the best skeleton model on side views (0.857 vs 0.762), but weaker on front/back (0.909) [S9 `camera_view_d.csv`].
- **Dev:** more deadlift false positives on clips under (d): 1.00 % vs 0.33 % for EfficientGCN [S7].
- **Fit3D:** 35 of 70 push-ups predicted as tricep_dips; back-oblique accuracy 0.667, front-oblique 0.969 [S10].

## 6. Verdict

**Comparison only; not shipped.** Rule fixed before the test run [S9 `TEST_PLAN.md`]: *"EfficientGCN (d) is the
adopted model (Stages 6-8). Its test macro-F1 is the headline number. The other 4 arms are reported as
comparisons only."* Stage 7 trained every arm with its authors' recipe and no tuning, decided before running [S7 README].

CTR-GCN is **level with EfficientGCN A2** on dev, test and Fit3D (every paired CI includes 0), but it is 4.7x
larger, 2.5-3x slower, and non-commercial only. No reason to replace EfficientGCN.
