# Stage 7: skeleton model comparison on A2 data and folds

Validation only. The test set (hash 9c5a1976) was not read: it is closed and still unopened.

## Question

Does another published skeleton model beat our EfficientGCN-B0 (A2), and how does Ali's original
EfficientGCN setup do on the same clips and folds?

## Setup (fixed before running)

- **Data and folds.** Same for every arm:
  - Clips: the 328 A2 dev clips (291 dev + 37 YouTube, no Instagram).
  - Split: `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json`, 5 StratifiedGroupKFold folds
    grouped by subject.
  - Seeds: 0 and 1.
  - Skeletons: v2 (`data/processed/skeletons_v2_dev_v3`).
- **Scoring.** The same evaluation code (`scripts/eval_models.py`) scores every arm.
  - Each run is scored at its last epoch. No checkpoint is chosen on the validation folds.
  - Every clip gets one out-of-fold prediction per seed.
  - Option (a): windows every 15 frames; the clip score is the mean of window logits.
  - Option (d): windows at every frame, mirror averaging, and the mean of the seed-0 and seed-1 models.
  - The CIs are 95% bootstrap intervals over clips. The difference versus EfficientGCN is paired on the
    same clips.
- **No tuning.** Each model was trained with its authors' published recipe. No setting was tuned on our folds.

| Arm | Model and input | Training recipe |
|---|---|---|
| efficientgcn | EfficientGCN-B0 (config 3001); 3 branches (joint, velocity, bone) × (xyz + mask); 60-frame windows; 19 body joints | The existing Stage 6 A2 runs (`s6_sgkf_a2_*`), not re-run. 35 epochs, batch 16, mirror augmentation 0.5 |
| ctrgcn | CTR-GCN (Chen et al., ICCV 2021), ported in `src/research/models/ctrgcn.py`; one 9-channel stream (joint, velocity and bone xyz); same windows, joints and mirror augmentation | Authors' NW-UCLA config: SGD Nesterov, lr 0.1, batch 16, 65 epochs, ×0.1 at epoch 50, 5 warm-up epochs, weight decay 1e-4, dropout 0 |
| stgcn | ST-GCN (Yan et al., AAAI 2018), ported in `src/research/models/stgcn.py`; same 9-channel stream, windows, joints and mirror augmentation | Authors' NTU-xsub config with the learning rate scaled to batch 16: lr 0.1 × 16/64 = 0.025, 80 epochs, ×0.1 at epochs 10 and 50, weight decay 1e-4, dropout 0.5, edge importance on |
| original | Ali's EfficientGCN setup (`scripts/train_original_sgkf.py`, which uses his own code)<br>• His relative coordinates: mid-hip origin, divided by torso length<br>• All 33 MediaPipe joints<br>• Whole clip resampled to 300 frames, then to 150<br>• His joint/velocity/bone features (6 channels each)<br>• His graph (`gym-xsub`)<br>• No windows and no mirror augmentation | His config 3001: SGD lr 0.05, batch 8, 70 epochs, cosine schedule with 10 warm-up epochs, stepped per iteration |

**Graphs.** Both ports use our 19-joint body layout.
- CTR-GCN uses its own "spatial" graph: identity, normalised inward edges, normalised outward edges.
- ST-GCN's "spatial" graph is identical to our `body_graph().A`, which `tests/test_model_ports.py` checks.
- The mask channel is not given to CTR-GCN or ST-GCN, because they have no mask input. Missing joints are
  already zero.

**Original arm details.**
- His low-pose filter (pose ratio < 0.3) would apply to training clips only, but it dropped 0 clips in every fold.
- For option (a), the model sees one input per clip, because his setup has no windows.
- For option (d), the score averages the plain and mirrored clip for both seeds' models.
- It has no deadlift false-positive rate per window, because it predicts whole clips only.
- The coordinates rebuilt for the 291 v2 dev clips are identical to the existing `skeletons_rel_v2` files.

## Results (328 clips, pooled out-of-fold)

Columns:
- **(a) macro-F1:** the mean of the two seeds; brackets give each seed's own 95% CI.
- **(d) macro-F1:** one 2-seed ensemble with its 95% CI.
- **Δ:** paired difference versus EfficientGCN under the same option.
- **Deadlift false positives (FP):** the share of non-deadlift clips, or windows, predicted as deadlift.
- **ms per clip:** inference on the RTX 3080 Laptop GPU for a median-length clip (150 frames).
  - Option (a): 7 windows (one input for the original arm).
  - Option (d): 91 windows × 2 mirror × 2 models = 364 inputs (4 for the original arm).
  - Each time is the median of 50 runs.

| Arm | (a) macro-F1 (per-seed CI) | (a) accuracy | (a) Δ vs EffGCN [CI] | (d) macro-F1 [CI] | (d) accuracy | (d) Δ vs EffGCN [CI] | Deadlift FP, (d) clips / windows | Errors per seed (a) / (d) | Params | GFLOPs per input | ms per clip (a) / (d) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **efficientgcn** | **0.916** (s0 [0.887, 0.949], s1 [0.873, 0.938]) | 0.919 | n/a | **0.935** [0.905, 0.959] | 0.936 | n/a | 0.33% / 1.45% | 26.5 / 21 | **0.30 M** | **0.24** | 13.6 / 174 |
| ctrgcn | **0.928** (s0 [0.909, 0.960], s1 [0.885, 0.947]) | 0.928 | +0.012 [−0.008, +0.035] | 0.933 [0.902, 0.958] | 0.936 | −0.002 [−0.024, +0.020] | 1.00% / 1.46% | 23.5 / 21 | 1.43 M | 0.67 | 33.8 / 520 |
| stgcn | 0.869 (s0 [0.840, 0.912], s1 [0.819, 0.896]) | 0.872 | **−0.047 [−0.079, −0.016]** | 0.893 [0.856, 0.926] | 0.899 | **−0.042 [−0.077, −0.008]** | 1.00% / 1.11% | 42 / 33 | 3.08 M | 1.29 | 8.0 / 239 |
| original | 0.901 (s0 [0.879, 0.943], s1 [0.846, 0.922]) | 0.901 | −0.015 [−0.050, +0.019] | 0.924 [0.888, 0.952] | 0.927 | −0.011 [−0.049, +0.023] | 0.33% / n/a | 32.5 / 24 | 0.35 M | 1.18 | 16.9 / 29.5 |

Under option (a), the deadlift false-positive rates for clips and windows are:

| Arm | Clips | Windows |
|---|---|---|
| efficientgcn | 1.00% | 1.62% |
| ctrgcn | 1.00% | 1.50% |
| stgcn | 1.50% | 1.27% |
| original | 1.16% | n/a |

The EfficientGCN rows reproduce the Stage 6 numbers exactly: 0.9157 for (a) and 0.9351 for (d).

### Per-class F1

| Class | effgcn a | effgcn d | ctrgcn a | ctrgcn d | stgcn a | stgcn d | original a | original d |
|---|---|---|---|---|---|---|---|---|
| barbell_biceps_curl | 0.913 | 0.913 | 0.910 | 0.931 | 0.857 | 0.893 | 0.892 | 0.944 |
| chest_fly_machine | 0.880 | 0.933 | 0.888 | 0.889 | 0.875 | 0.880 | 0.957 | 0.939 |
| deadlift | 0.919 | 0.963 | 0.908 | 0.889 | 0.855 | 0.868 | 0.881 | 0.943 |
| lateral_raise | 0.889 | 0.904 | 0.918 | 0.944 | 0.883 | 0.930 | 0.915 | 0.932 |
| leg_raises | 0.938 | 0.950 | 0.962 | 0.974 | 0.833 | 0.857 | 0.907 | 0.947 |
| pull_up | 0.939 | 0.920 | 0.960 | 0.980 | 0.959 | 0.980 | 0.887 | 0.885 |
| push_up | 0.965 | 0.980 | 0.975 | 0.980 | 0.939 | 0.959 | 0.964 | 0.949 |
| squat | 0.920 | 0.947 | 0.911 | 0.912 | 0.835 | 0.877 | 0.885 | 0.885 |
| tricep_dips | 0.870 | 0.905 | 0.923 | 0.894 | 0.818 | 0.809 | 0.878 | 0.900 |
| tricep_pushdown | 0.924 | 0.936 | 0.921 | 0.936 | 0.837 | 0.882 | 0.844 | 0.913 |

The confusion matrices are in `confusion_<arm>_<option>.csv` (rows are true classes, columns are predictions).
The per-clip predictions for every arm, option and seed are in `predictions_clips.csv`.

## Reading

- **CTR-GCN is level with EfficientGCN, not better.**
  - Under (a) it is +0.012 higher, but the paired CI [−0.008, +0.035] includes 0.
  - Under (d), the option we adopted, the two are equal (−0.002 [−0.024, +0.020]).
  - CTR-GCN has 4.7× the parameters, and 2.8× the FLOPs per window.
  - On the GPU it is 2.5× slower for (a) and 3× slower for (d).
  - Its deadlift false-positive rate on clips under (d) is higher: 1.00% versus 0.33%.
- **ST-GCN is clearly worse.** It is 0.042–0.047 lower under both options, and both CIs exclude 0. It also has
  the most parameters.
- **Ali's original setup is close to A2 on the same data.** Its paired difference is −0.015 for (a) and
  −0.011 for (d), and both CIs include 0.
  - It is the cheapest arm under (d): one whole-clip input instead of 91 windows.
  - But each input is expensive (1.18 GFLOPs, almost as much as ST-GCN), because it uses 150 frames and 33 joints.
  - A single forward pass over the whole clip cannot give live, per-window predictions. Our windowed models
    can.
- No arm gives a reason to replace EfficientGCN-B0 with option (d). It keeps the best accuracy-to-cost ratio
  and the lowest deadlift false-positive rate on clips under (d): 0.33%, the same as the original arm.

## Caveats

- **Single models.** Each arm is one model per seed. The published CTR-GCN results use a 4-stream ensemble
  (joint, bone, joint motion, bone motion); that ensemble was not run here.
- **Input adaptation.** CTR-GCN and ST-GCN see our 9 channels as one stream (Default 1). They do not see
  the mask channel.
- **Original arm differences.** It keeps the v2 skeletons and folds of A2, not his old data. Its filter applies
  to training clips only, and it is scored at the last epoch, not the best epoch on the evaluation set. These
  were fixed before running.
- **Extra checkpoint not used.** `train_research.py` also writes a `best.pt` during CTR-GCN and ST-GCN runs.
  It is not used; every score comes from the last epoch.
- **Confidence intervals.** These are validation folds of 328 clips, so the intervals are wide.
  Differences of about 0.02 are within noise.

## Credit and licences

- **CTR-GCN.**
  - Paper: Y. Chen, Z. Zhang, C. Yuan, B. Li, Y. Deng, W. Hu, "Channel-wise Topology Refinement Graph
    Convolution for Skeleton-Based Action Recognition", ICCV 2021.
  - Code: https://github.com/Uason-Chen/CTR-GCN (`model/ctrgcn.py`).
  - **Licence: CC BY-NC 4.0, non-commercial use only.** The port in `src/research/models/ctrgcn.py` carries
    the same licence and is only for this research comparison. It must not ship in a commercial product.
- **ST-GCN.**
  - Paper: S. Yan, Y. Xiong, D. Lin, "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action
    Recognition", AAAI 2018.
  - Code: https://github.com/yysijie/st-gcn (`net/st_gcn.py`, `net/utils/tgcn.py`, commit 221c0e1).
  - Licence: BSD 2-Clause. The full licence text is in the file header.
- **EfficientGCN.** Y.-F. Song, Z. Zhang, C. Shan, L. Wang, "Constructing Stronger and Faster Baselines for
  Skeleton-based Action Recognition", TPAMI 2022 (existing code in `src/model`).

## Files

- `run_models.ps1`: runs the 30 training runs; the log is in `model_runs.log` (30/30 exit 0, about 11 h on the GPU).
- `scripts/eval_models.py`: scoring; it wrote `summary.csv`, `summary.json`, `per_class_f1.csv`,
  `confusion_*.csv` and `predictions_clips.csv`.
- `scripts/bench_models.py`: benchmark; it wrote `bench.json`.
- Run outputs: `workdir/research/s7_{orig,ctrgcn,stgcn}_s{0,1}_f{0..4}` (not committed).

To reproduce:

```
powershell results/stage_7_model_comparison/run_models.ps1 original ctrgcn stgcn
python scripts/eval_models.py --out results/stage_7_model_comparison --device cuda:0
python scripts/bench_models.py --out results/stage_7_model_comparison --device cuda:0
```
