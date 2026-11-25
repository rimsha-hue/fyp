# Stage 8: video model (V-JEPA 2 ViT-L, frozen) vs skeleton EfficientGCN (d)

These are validation results only. The test set (hash 9c5a1976) was not read: it is still closed.

## Question

Our EfficientGCN-B0 model classifies exercises from skeletons. Does a large pretrained video model, which
sees the original RGB frames, beat it on the same clips and folds? Only a small head is trained on our data.

## Setup (fixed before running)

**Data and folds.** These match Stage 6 and Stage 7 exactly.
- Clips: the 328 A2 dev clips (291 dev and 37 YouTube; no Instagram).
- Split: `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json`, with 5 StratifiedGroupKFold
  folds grouped by subject.
- Seeds: 0 and 1, so 10 probe runs.

**Model.**
- Encoder: V-JEPA 2 ViT-L (Assran et al., arXiv 2506.09985). It is loaded from Hugging Face as
  `facebook/vjepa2-vitl-fpc64-256`, pinned to revision `b3c1679b7c34d3255ef3547f27c7b226aefab26f`.
  - Licence: MIT, confirmed on the model card.
  - Only the encoder is used (the predictor is not run). Its weights are frozen.
  - It has 303.9 M parameters and outputs 2048 tokens × 1024 for each 16-frame, 256 px segment.
- Probe: the authors' attentive probe (`AttentiveClassifier`): 3 self-attention blocks, then 1
  cross-attention block with one query token, 16 heads. It has 49.3 M trainable parameters.
- Our copy of the authors' code is in `src/research/vjepa2/`. It contains the probe, the schedules, the video
  transforms, RandAugment, random erasing and the frame sampler. The credit and full MIT licence text are in
  `__init__.py`.

**Probe recipe.** This is the authors' SSv2 ViT-L recipe (`configs/eval/vitl/ssv2.yaml` and
`evals/video_classification_frozen/eval.py`).
- Frames: 16 frames per segment at a frame step of 4, taken at the video's native fps, with 2 segments per
  clip.
- Evaluation input: 3 spatial views. Training input: 1 augmented view per draw.
- Training: 20 epochs, AdamW, cosine schedule to 0 (stepped every iteration), fp16 autocast with GradScaler,
  cross-entropy loss.
- The last epoch is scored. Nothing is chosen on the validation folds.

**Where we depart from the authors**, all decided before running:

| | Authors | Here | Why |
|---|---|---|---|
| Heads | 20 heads (an lr × wd grid); the best head on validation is reported | **One head**: lr 3e-4, wd 0.8 (the middle of the {1e-3, 3e-4, 1e-4} × {0.8} grid that their SSv2 and Diving-48 recipes share) | Picking the best of 20 heads on our validation folds would be tuning on validation |
| Batch | Global batch of hundreds | 16, lr not rescaled (AdamW), 340 steps per run | Only about 262 training clips per fold |
| Augmentation | Fresh on every epoch, online | 20 augmented draws per clip cached once; epoch e uses draw e | The encoder is frozen, so cached features are equivalent. Each epoch still sees a fresh draw. |
| Preprocessing | Their transforms | Their transforms (copied), **not** the HF video processor | The HF processor's single centre crop cuts off visible joints in 50% of frames. The authors' 3 views together cover the whole frame. |
| Prediction | Mean of the 3 views | **(a)** mean of the 3 views' logits. **(d)** (a) plus the horizontally flipped input, plus the mean of the 2 seeds' probes, all averaged in logits | (d) mirrors EfficientGCN's adopted option (d): mirror TTA and a 2-seed ensemble |

**Clip sources.** Every A2 clip has its video, and none are missing.
- 247 dev clips: the original video in `data/raw/videos`, matched by file name and SHA-256 against the
  manifest.
- 44 dev clips (`push_up`): the manifest has no SHA-256 for these rows. They are matched by a unique file
  name plus an exact frame-count match against the skeletons.
- 37 YouTube clips: no stand-alone file exists. Their frames come from `data/processed/frames_new` over the
  first-to-last frame range in `data/metadata/new_clips_v2.csv`. These are the same frames the skeletons were
  extracted from.
- Of the 291 dev videos, 269 are .mp4 and 22 are .MOV.
- For every clip, the decoded frame count equals the skeleton frame count (0 mismatches). The video and the
  skeleton models therefore see the same footage.

**Scoring.** All scores come from `scripts/eval_models.py`, the same code as Stage 7.
- Clip-level, pooled out-of-fold.
- (a): the mean macro-F1 of the 2 seeds, with each seed's 95% bootstrap CI.
- (d): one 2-seed ensemble, with its CI.
- Δ: the paired bootstrap difference on the same clips.

## Results (328 clips, pooled out-of-fold)

| Arm | (a) macro-F1 (per-seed CI) | (a) acc | (a) Δ vs EffGCN (a) | (a) Δ vs EffGCN (d) | (d) macro-F1 [CI] | (d) acc | (d) Δ vs EffGCN (d) | Deadlift FP clips (a) / (d) | Errors per seed (a) / (d) |
|---|---|---|---|---|---|---|---|---|---|
| EfficientGCN (skeleton) | 0.916 (s0 [0.887, 0.949], s1 [0.873, 0.938]) | 0.919 | n/a | n/a | **0.935** [0.905, 0.959] | 0.936 | n/a | 1.00% / 0.33% | 26.5 / 21 |
| V-JEPA 2 + probe (video) | **0.942** (s0 [0.917, 0.969], s1 [0.906, 0.963]) | 0.947 | +0.026 [−0.004, +0.056] | +0.007 [−0.023, +0.037] | 0.941 [0.911, 0.964] | 0.945 | +0.006 [−0.024, +0.036] | 0.50% / 0.66% | 17.5 / 18 |

- Within V-JEPA 2, option (d) minus option (a) is −0.001 [−0.013, +0.013]. Flip TTA and the seed ensemble
  add nothing.
- The deadlift FP rate per window is n/a for the video arm, because it predicts whole clips.

**Reading.** V-JEPA 2 is **level with EfficientGCN (d), not better.**
- Every paired CI includes 0.
- The closest call is (a) against (a): +0.026, CI [−0.004, +0.056].
- Under the adopted option (d), the gap is +0.006.

### Where the errors are (option d)

| | V-JEPA 2 | EfficientGCN |
|---|---|---|
| Clips wrong | 18 | 21 |
| Wrong in both | 8 | 8 |
| Accuracy, 291 dev clips | **0.959** | 0.931 |
| Accuracy, 37 YouTube clips | 0.838 (6 wrong) | **0.973** (1 wrong) |

Both models get these clips wrong: lateral raise_16, leg raises_16, new_pullup_band_front_01, push-up_18,
squat_18, squat_19, tricep dips_7 and tricep pushdown_33.

V-JEPA 2 alone gets these clips wrong:
- **6 YouTube clips:** new_curl_cable_front_01, new_curl_db_front_01, new_latraise_cable_front_01,
  new_legraise_lying_side_01 and new_squat_barbell_side_01 (plus the band pull-up both miss).
- **Dev clips:** barbell biceps curl_45, deadlift_26, deadlift_31, tricep dips_8 and tricep pushdown_45.

In option (a), V-JEPA 2 labels 6 squat clips as pull-up (2 in option d). EfficientGCN makes no such
mistake.

### Per-class F1

| Class | EffGCN (a) | EffGCN (d) | V-JEPA 2 (a) | V-JEPA 2 (d) |
|---|---|---|---|---|
| barbell_biceps_curl | 0.913 | 0.913 | 0.952 | 0.952 |
| chest_fly_machine | 0.880 | 0.933 | 0.979 | 0.979 |
| deadlift | 0.919 | 0.963 | 0.964 | 0.926 |
| lateral_raise | 0.889 | 0.904 | 0.936 | 0.943 |
| leg_raises | 0.938 | 0.950 | 0.923 | 0.923 |
| pull_up | 0.939 | 0.920 | 0.893 | 0.920 |
| push_up | 0.965 | 0.980 | 0.960 | 0.960 |
| squat | 0.920 | 0.947 | 0.909 | 0.912 |
| tricep_dips | 0.870 | 0.905 | 0.925 | 0.927 |
| tricep_pushdown | 0.924 | 0.936 | 0.979 | 0.968 |

The confusion matrices are in `confusion_{efficientgcn,vjepa2}_{a,d}.csv`. In option (a), rows are the true
class and the counts cover both seeds' predictions. In option (d), each clip is counted once.

## Cost (RTX 3080 Laptop GPU, 16 GB)

| | EfficientGCN-B0 | V-JEPA 2 + probe |
|---|---|---|
| Parameters | 0.30 M (all trained) | 353.2 M total: 303.9 M frozen encoder + **49.3 M trainable** probe |
| GFLOPs | 0.24 per window | 828 per encoder segment, 266 per probe call. Per clip: 5,766 (a) / 13,130 (d) |
| ms per clip (a) / (d) | 13.6 / 174 (median clip, 150 frames) | **744 / 2,029** |
| Peak GPU memory | not measured (tiny model) | Inference: 2.48 GB (a) / 3.06 GB (d). Probe training: 4.18 GB. Feature extraction: 1.92 GB |
| Input needed | Skeletons (MediaPipe on device) | RGB video, 2 × 16 frames per clip at 256 px |

The ms per clip for V-JEPA 2 is the median of 50 runs:
- Option (a): 6 encoder inputs (2 segments × 3 views) and 3 probe calls.
- Option (d): 12 encoder inputs and 2 probes × 6 calls.
- Frame decoding and resizing are excluded.

Compute used for this stage:
- Feature cache: 2 h 38 min. It holds 328 clips at about 218 MB each, 71.5 GB in total, and is not committed
  (`workdir/research/s8_vjepa2_feats`).
- Probes: 10 runs of 15 to 22 min, 2 h 41 min in total.
- The full log is in `vjepa2_runs.log`.

V-JEPA 2 is about 55× slower per clip than EfficientGCN under (a) and about 12× slower under (d). It also
has about 1,170× the parameters. It needs the video itself, not a skeleton stream, which matters for live
use and for privacy.

## Caveats

**Small-data risk.** We train a probe with 49.3 M parameters on about 262 clips per fold.
- Final training accuracy is 0.97–0.99, so the probe fits the training folds almost completely.
- Per-fold validation accuracy varies from 0.905 to 1.000 across the 10 runs.
- The authors' 20-head grid search was replaced by one fixed head, so this is not the best V-JEPA 2 can
  do. It is the honest result without tuning on validation.
- With 328 clips the CIs are about ±0.03, so a real gap smaller than that cannot be detected.

**Background-cue caveat.** The video model sees the whole frame: gym, equipment, camera angle, clothing and
lighting. The skeleton model sees only joint positions.
- Many dev clips of one class were filmed in the same place. Folds are grouped by subject, not by location
  or recording session, so background and equipment can leak class information across folds.
- On the 37 YouTube clips, which come from other places, cameras and equipment (cable, dumbbell, band),
  V-JEPA 2 drops to 0.838 accuracy while EfficientGCN keeps 0.973. Those 6 errors against 1 come from a
  small subset, but they point the same way.
- Its 6 squat → pull-up errors in option (a) could also come from scene cues (a rack or bar in view) rather
  than movement.
- Its dev-clip advantage may therefore partly reflect the setting rather than the exercise, and may not hold
  on new users in new places.
- No background masking or cross-location test was run. That would be the next check, if this direction
  were pursued.

## Decision

**Keep EfficientGCN (d).**
- V-JEPA 2 is not significantly better: +0.006 [−0.024, +0.036] under (d).
- It is worse on the out-of-domain YouTube clips.
- It costs about 12× to 55× more inference time and about 1,170× the parameters.
- It needs RGB video rather than a skeleton stream.

## Reproduce

```powershell
.\results\stage_8_video\run_vjepa2.ps1        # feature cache (resumes) + 10 probes
python scripts/eval_models.py --arms efficientgcn vjepa2 --out results/stage_8_video --device cuda:0
python scripts/bench_vjepa2.py --out results/stage_8_video --device cuda:0
```

The code is `scripts/vjepa2_features.py`, `scripts/train_vjepa2_probe.py`, `scripts/bench_vjepa2.py` and
`src/research/vjepa2/`. The tests are in `tests/test_vjepa2.py`.
