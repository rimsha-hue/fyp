# ST-GCN (comparison model)

Sources (paths relative to `recognition_module/`):

| Key | File(s) |
|---|---|
| [F] | `results/final_stgcn/README.md`, `run_config_s0.json`, `final_runs.log` |
| [S7] | `results/stage_7_model_comparison/README.md`, `summary.csv`, `per_class_f1.csv`, `bench.json`, `confusion_stgcn_d.csv` |
| [S9] | `results/stage_9_test/summary.csv`, `per_class_f1.csv`, `camera_view_d.csv`, `confusion_stgcn_d.csv`, `TEST_PLAN.md` |
| [S10] | `results/stage_10_fit3d/summary.csv` (set `all`), `per_class_f1.csv`, `by_view.csv`, `confusion_all_stgcn_d.csv` |

## 1. What the model is

- **ST-GCN** (Yan, Xiong, Lin, "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action
  Recognition", AAAI 2018): the first widely used graph network for skeleton actions.
- **Input: skeletons.** The same 19 joints, 60-frame windows and mirror augmentation as EfficientGCN, as one
  9-channel stream (no mask input) [S7 README]. Its "spatial" graph equals our `body_graph().A`
  (checked by `tests/test_model_ports.py`).
- Ported from the authors' code in `src/research/models/stgcn.py`.
- **Size:** 3,079,406 parameters; 1.285 GFLOPs per window [S7 `bench.json`].
- **Licence:** port BSD 2-Clause (notice in the file); our weights CC BY-NC-SA 4.0.

## 2. How we ran it

| Item | Value | Source |
|---|---|---|
| Data, classes, split, input | as EfficientGCN A2: 328 dev clips, 10 classes, 5 person-grouped folds, 19 joints, 30 fps, 60-frame windows | [S7] |
| Recipe | authors' NTU-xsub config, lr scaled to batch 16: SGD lr 0.025 (0.1 x 16/64), **80 epochs**, lr x0.1 at epochs 10 and 50, weight decay 1e-4, dropout 0.5, edge importance on | [S7 README], `run_config_s0.json` (`recipe`) |
| Tuning | none on our folds | [S7 README] |
| Seeds | 0 and 1, last epoch kept | [F] |
| Hardware, time | RTX 3080 Laptop GPU; 11.1 and 11.3 min | [F] `final_runs.log` |

Command (from `scripts/run_final_arms.ps1`):
`python scripts/train_research.py --model stgcn --epochs 80 --batch 16 --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json --skeletons-root data/processed/skeletons_v2_dev_v3 --all-dev --seed 0 --device cuda:0`.
Dev runs: `results/stage_7_model_comparison/run_models.ps1`.

## 3. Option (a) and option (d)

**Option (a)** averages the logits of windows taken every 15 frames, per seed model (mean of the two seeds).
**Option (d)** uses a window at every frame, averages each window with its left-right mirror, then averages the
two seed models. Same definitions for every model [S7 README].

## 4. Results

| Evaluation | Macro-F1 [95% CI] | Accuracy | Source |
|---|---|---|---|
| Dev, option (a) | 0.869 | 0.872 | [S7] |
| **Dev, option (d)** | **0.893 [0.856, 0.926]** | 0.899 | [S7] |
| Dev minus EfficientGCN A2, paired: (a) / (d) | **-0.047 [-0.079, -0.016]** / **-0.042 [-0.077, -0.008]** | | [S7] |
| Test, option (a) | 0.798 | 0.794 | [S9] |
| **Test, option (d)** | **0.813 [0.712, 0.889]** | 0.809 | [S9] |
| Test (d) minus EfficientGCN A2 (d), paired | -0.077 [-0.168, +0.012] | | [S9] |
| Test (a) minus EfficientGCN A2 (d), paired | **-0.092 [-0.174, -0.019]** | | [S9] |
| **Fit3D (d)** | 0.886 [0.852, 0.916] (5 classes) | **0.781** [0.752, 0.810] | [S10] |
| Fit3D (d) minus EfficientGCN A2 (d), macro-F1 | **-0.034 [-0.065, -0.007]** | | [S10] |

Bold differences have a CI that excludes 0 (a real difference, not noise).

**Per-class F1, option (d)** (`reports/figures/table_per_class_f1.md`):

| Class | Dev | Test | Fit3D |
|---|---|---|---|
| barbell_biceps_curl | 0.893 | **0.308** | 1.000 |
| chest_fly_machine | 0.880 | 0.667 | - |
| deadlift | 0.868 | 1.000 | 1.000 |
| lateral_raise | 0.930 | 0.769 | 0.906 |
| leg_raises | 0.857 | 0.889 | - |
| pull_up | 0.980 | 0.909 | - |
| push_up | 0.959 | 0.960 | 0.600 |
| squat | 0.877 | 1.000 | 0.921 |
| tricep_dips | 0.809 | 0.889 | - |
| tricep_pushdown | 0.882 | 0.741 | - |

**Speed and size** [S7 `bench.json`]: 3.08 M parameters (10x EfficientGCN), 1.285 GFLOPs per window;
GPU 8.0 ms (a) / 239 ms (d) per 150-frame clip.

## 5. What went wrong

- **Test:** 13 wrong clips; 7 curls -> tricep pushdown, 3 chest fly machine -> lateral raise
  [S9 `confusion_stgcn_d.csv`]. Oblique views 0.720, side 0.762 [S9 `camera_view_d.csv`].
- **Dev:** 33 wrong clips of 328, the most of the skeleton models [S7].
- **Fit3D:** 35 of 70 push-ups -> tricep_dips; 6 lateral raises -> squat; front-oblique 0.896 [S10].

## 6. Verdict

**Comparison only; clearly worse.** Rule fixed before the test run [S9 `TEST_PLAN.md`]: *"EfficientGCN (d) is the
adopted model (Stages 6-8). Its test macro-F1 is the headline number. The other 4 arms are reported as
comparisons only."* ST-GCN is significantly below EfficientGCN A2 on dev (both options), on test under (a), and
on Fit3D, while being 10x larger.
