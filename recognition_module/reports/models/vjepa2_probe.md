# V-JEPA 2 (frozen) + attentive probe (video comparison model)

Sources (paths relative to `recognition_module/`):

| Key | File(s) |
|---|---|
| [F] | `results/final_vjepa2/README.md`, `run_config_s0.json`, `final_runs.log` |
| [S8] | `results/stage_8_video/README.md`, `summary.csv`, `per_class_f1.csv`, `bench_vjepa2.json`, `confusion_vjepa2_d.csv` |
| [S9] | `results/stage_9_test/README.md`, `summary.csv`, `per_class_f1.csv`, `camera_view_d.csv`, `TEST_PLAN.md` |
| [S10] | `results/stage_10_fit3d/README.md`, `summary.csv` (set `all`), `per_class_f1.csv`, `by_view.csv`, `confusion_all_vjepa2_d.csv` |

## 1. What the model is

- **V-JEPA 2 ViT-L** (Assran et al., Meta FAIR, arXiv 2506.09985, 2025): a large video model pretrained on
  internet video. We keep it **frozen** and train only a small head on top: the authors' **attentive probe**
  (4 attention blocks, 16 heads).
- **Input: RGB video**, not skeletons: 2 segments x 16 frames at 256 px, 3 spatial views [S8 README].
- **Size:** 303.9 M frozen encoder parameters + **49.3 M trainable** probe parameters = 353.2 M [S8 `bench_vjepa2.json`].
- **Licence:** V-JEPA 2 code and weights MIT (Meta). The encoder is **not** in our Release; download it from
  Hugging Face (`facebook/vjepa2-vitl-fpc64-256`, revision `b3c1679b`). Our probe weights: CC BY-NC-SA 4.0.

## 2. How we ran it

| Item | Value | Source |
|---|---|---|
| Data, classes, split | as every arm: 328 dev clips (291 + 37 YouTube), 10 classes, 5 person-grouped folds | [S8] |
| Frames | 16 per segment, frame step 4, native fps, 2 segments; training 1 augmented view, evaluation 3 views | [S8 README] |
| Recipe | authors' SSv2 ViT-L probe recipe: AdamW, **20 epochs**, cosine to 0 (per iteration), batch 16, fp16 autocast | [S8 README], `run_config_s0.json` (`recipe`) |
| One head, fixed in advance | lr 3e-4, weight decay 0.8 (the middle of the authors' grid), instead of picking the best of 20 heads on our folds | [S8 README] |
| Augmentation | the authors' transforms; 20 augmented draws per clip cached once, epoch e uses draw e | [S8 README] |
| Seeds | 0 and 1, last epoch kept | [F] |
| Hardware, time | RTX 3080 Laptop GPU; probes 18.9 and 18.9 min; the frozen feature cache took 2 h 38 min once (71.5 GB, not shipped) | [F] `final_runs.log`, [S8 README] |

Commands: `python scripts/vjepa2_features.py --device cuda:0` (feature cache), then
`python scripts/train_vjepa2_probe.py --all-dev --seed 0 --device cuda:0`. Dev runs: `results/stage_8_video/run_vjepa2.ps1`.

## 3. Option (a) and option (d)

For the skeleton models, option (a) averages windows every 15 frames and option (d) averages every window, its
mirror and both seeds. For this video model: **(a)** = mean of the 3 views' logits; **(d)** = (a) plus the
horizontally flipped video, averaged over the 2 seeds' probes. This mirrors EfficientGCN's option (d) [S8 README].

## 4. Results

| Evaluation | Macro-F1 [95% CI] | Accuracy | Source |
|---|---|---|---|
| Dev, option (a) | 0.942 | 0.947 | [S8] |
| **Dev, option (d)** | **0.941 [0.911, 0.964]** | 0.945 | [S8] |
| Dev (d) minus EfficientGCN A2 (d), paired | +0.006 [-0.024, +0.036] | | [S8] |
| Dev, 291 original clips / 37 YouTube clips (accuracy) | | 0.959 / **0.838** (EfficientGCN 0.931 / **0.973**) | [S8 README] |
| **Test, option (d)** | **1.000 [1.000, 1.000]** | 1.000 (68/68) | [S9] |
| Test (d) minus EfficientGCN A2 (d), paired | **+0.110 [+0.050, +0.200]** | | [S9] |
| **Fit3D (d)** | 0.893 [0.864, 0.916] (5 classes) | **0.800** [0.769, 0.823] | [S10] |
| Fit3D minus EfficientGCN A2 (d), macro-F1: (a) / (d) | **-0.055 [-0.089, -0.032]** / **-0.026 [-0.050, -0.001]** | | [S10] |

**Per-class F1, option (d)** (`reports/figures/table_per_class_f1.md`):

| Class | Dev | Test | Fit3D |
|---|---|---|---|
| barbell_biceps_curl | 0.952 | 1.000 | 0.923 |
| chest_fly_machine | 0.979 | 1.000 | - |
| deadlift | 0.926 | 1.000 | 0.971 |
| lateral_raise | 0.943 | 1.000 | 0.933 |
| leg_raises | 0.923 | 1.000 | - |
| pull_up | 0.920 | 1.000 | - |
| push_up | 0.960 | 1.000 | 0.667 |
| squat | 0.912 | 1.000 | 0.972 |
| tricep_dips | 0.927 | 1.000 | - |
| tricep_pushdown | 0.968 | 1.000 | - |

**Speed and size** [S8 `bench_vjepa2.json`]: 744 ms (a) / 2,029 ms (d) per clip on the RTX 3080 (frame decoding
excluded), 5,766 / 13,130 GFLOPs per clip, peak GPU memory 2.48 / 3.06 GB. About 55x (a) and 12x (d) slower than
EfficientGCN, with about 1,170x the parameters [S8 README].

## 5. What went wrong

- **Out-of-domain clips.** On the 37 YouTube dev clips (other places, cameras, equipment) accuracy falls to 0.838,
  while EfficientGCN keeps 0.973 [S8 README].
- **Fit3D:** below EfficientGCN; back-oblique accuracy 0.615 (the lowest), 35 of 70 push-ups -> tricep_dips, and
  errors no skeleton model makes: 5 of 35 curls -> lateral raise, deadlift -> squat [S10].
- **Scene cues.** It sees the whole frame (gym, equipment, camera set-up). Dev folds are grouped by person, not by
  place, so background and equipment can carry class information [S8 README, "Background-cue caveat"].

## 6. Verdict

**Comparison only; not shipped. Its perfect test score should not be read as better generalisation.**

- Stage 8 decision [S8 README]: *"Keep EfficientGCN (d). V-JEPA 2 is not significantly better: +0.006
  [-0.024, +0.036] under (d). It is worse on the out-of-domain YouTube clips. It costs about 12x to 55x more
  inference time and about 1,170x the parameters. It needs RGB video rather than a skeleton stream."*
- Rule fixed before the test run [S9 `TEST_PLAN.md`]: *"EfficientGCN (d) is the adopted model (Stages 6-8). Its
  test macro-F1 is the headline number. The other 4 arms are reported as comparisons only."*
- Why 1.000 on test is a warning, not a win: the 68 test clips come from the **same source dataset** as dev, so
  scene and equipment cues seen in training recur in test [S9 README]. On data from new places (YouTube clips,
  Fit3D) it is weaker than the skeleton model. The curl/pushdown pair that skeletons confuse looks different in
  equipment (barbell vs cable bar), which is exactly where whole-frame cues help.
