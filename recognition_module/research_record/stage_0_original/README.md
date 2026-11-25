# Stage 0: reconstructed baseline (reference result)

> **Reconstructed baseline** (`src/dataset/` restored from upstream EfficientGCNv1, tag `baseline-runnable`),
> **video-level split** (no subject grouping), **zero-filled missing frames**,
> **checkpoint selected on the eval set** (epoch 67). The number is therefore **optimistic**: an upper
> bound, not a result to report as generalisation performance.

## Result

| metric | value | 95% bootstrap CI |
|---|---|---|
| Top-1 | **88.71%** (110/124) | 83.1% to 93.5% |
| Macro-F1 | **0.885** | 0.800 to 0.934 |
| Weighted-F1 | 0.886 | |
| Mean eval loss | 0.4824 | |

Source: [`metrics.json`](metrics.json), [`per_class_metrics.csv`](per_class_metrics.csv),
[`confusion_matrix.png`](confusion_matrix.png), [`top_confusions.txt`](top_confusions.txt), [`eval_log.txt`](eval_log.txt).

- Top-5 (98.39%) is **meaningless** with 22 classes and is not reported.
- Best eval top-1 was first reached at epoch 67 (and again at 70). The processor keeps a checkpoint only when eval
  top-1 is strictly better, so the saved weights are from **epoch 67**. There is no separate validation set.
- Training accuracy reaches 99-100%. With 504 samples per epoch, the model overfits.
- 14 errors, all between look-alike exercises: pull_up->lat_pulldown 2, incline->bench 2, barbell_curl->hammer_curl 2,
  then 1 each: t_bar_row<->deadlift, lateral_raise->tricep_pushdown, lat_pulldown->shoulder_press,
  hip_thrust->leg_extension, decline->bench, bench->incline, bench->deadlift.
- Single seed (1), and the run is not deterministic (`cudnn.benchmark=True`, unseeded DataLoader workers).

### Per-class eval counts (small)

Eval has 124 clips. **plank has 1 and decline_bench_press has 2** (per-class F1 is reported as "insufficient data").
Six more classes have only 3-4 eval clips (hip_thrust, hammer_curl, leg_extension, leg_raises, t_bar_row, tricep_dips: 4;
romanian_deadlift, russian_twist, shoulder_press: 3). Full counts in [`split_counts.csv`](split_counts.csv).

## Setup

EfficientGCN-B0, config `3001` ([`config_3001_source.yaml`](config_3001_source.yaml); resolved run args in
[`config.yaml`](config.yaml)). 0.28M params, 0.94 GFLOPs. SGD lr 0.05, momentum 0.9, Nesterov, wd 1e-4, cosine,
70 epochs with 10 warm-up, CrossEntropy, batch 8. 504 train samples per epoch (506 packaged, `drop_last=True`), 124 eval.

- Exact command: [`launch_command.txt`](launch_command.txt). Training log: [`log.txt`](log.txt) (byte-identical copy
  of the run folder's log).
- Code: commit `75b6086` on `rimsha/research-pipeline` ([`git_hash.txt`](git_hash.txt), [`branch.txt`](branch.txt)).
  There were no uncommitted changes under `src/`, `configs/` or `scripts/` at run time.
- Environment: [`versions.txt`](versions.txt) (Python 3.11.9, torch 2.6.0+cu124, CUDA 12.4, cuDNN 9.1, mediapipe 0.10.35,
  RTX 3080 Laptop) and [`requirements_frozen.txt`](requirements_frozen.txt).
- Split files: SHA-256 with full relative paths in [`split_hashes.txt`](split_hashes.txt)
  (train_label.pkl `9fdc089e…0c1f`, eval_label.pkl `8d277c8f…0bc6`).

## How the data reaches the model (known problems)

1. **Split.** `gym_reader._split()` groups clips by class, shuffles with `random.Random(1)` and puts `round(0.8*n)`
   in train. This is a video-level split with no subject IDs, so the same person can be in train and eval.
2. **Missing-frame filter after the split.** `gym_reader.gendata()` skips a clip when `pose_ratio < min_pose_ratio`
   (`0.3`, config 3001), i.e. clips with **more than 70% zero frames**. **21 clips** are dropped
   ([`dropped_videos.csv`](dropped_videos.csv)). The filter runs **after** the split and logs nothing, so it silently
   changes class balance: 16 drops come from train and 5 from eval (bench_press 1, incline_bench_press 1,
   leg_extension 1, tricep_pushdown 2). Verified by `scripts/check_dropped_videos.py` ([`dropped_check.json`](dropped_check.json)):
   the dropped list == clips with pose_ratio < 0.3 == clips missing from the pickles. The highest missing rate
   among kept clips is 69.35%; the lowest among dropped clips is 72.41%.
3. **Zero-filled missing frames.** Frames with no detection are zero rows in `relative.npy` (8.66% of all frames,
   25-46% in the bench classes). They cause velocity spikes at every gap, and gap frequency correlates with class.
4. **Double resampling with last-frame padding.** `gym_reader._load_clip` subsamples clips with T >= 300 to 300 frames
   and pads clips with T < 300 by **repeating the last frame**. `feeder_gym` then resamples 300 -> 150 over all 300
   frames, padding included. `seq_lens` is stored in the pickle and loaded, but **never used**. The median clip
   (147 frames) becomes about 73 real frames plus about 77 copies of its last frame, and plank_7 (6,840 frames) is
   compressed about 45x. The length of the frozen tail reveals clip length (a possible shortcut).
5. **Graph.** All 33 MediaPipe points incl. 11 face points; centre = 23 (left hip); hips 23/24 connect to themselves
   (zero-length hip bones). `num_class = 22` is hard-coded in `src/dataset/__init__.py`.

## Data

Per-class frame and zero-frame counts: use [`npy_check_summary.csv`](npy_check_summary.csv) (per video) as the source
of truth. An earlier table in this README (per-video mean no-pose %) has been removed because it did not match the
frame-weighted numbers.

| class | videos | frames | no-pose % | dropped | train / eval |
|---|---|---|---|---|---|
| barbell_biceps_curl | 62 | 7,046 | 11.0 | 6 | 44 / 12 |
| bench_press | 61 | 5,960 | 27.4 | 4 | 46 / 11 |
| chest_fly_machine | 28 | 5,071 | 2.5 | 0 | 22 / 6 |
| deadlift | 32 | 5,127 | 2.4 | 0 | 26 / 6 |
| decline_bench_press | 11 | 4,476 | 46.1 | 3 | 6 / 2 |
| hammer_curl | 19 | 5,566 | 4.1 | 0 | 15 / 4 |
| hip_thrust | 18 | 6,009 | 9.9 | 0 | 14 / 4 |
| incline_bench_press | 33 | 7,106 | 25.7 | 1 | 26 / 6 |
| lat_pulldown | 51 | 6,276 | 11.9 | 2 | 39 / 10 |
| lateral_raise | 37 | 8,360 | 0.6 | 0 | 30 / 7 |
| leg_extension | 25 | 5,772 | 8.5 | 2 | 19 / 4 |
| leg_raises | 21 | 5,448 | 4.0 | 0 | 17 / 4 |
| plank | 7 | 9,887 | 0.5 | 0 | 6 / 1 |
| pull_up | 26 | 6,685 | 4.7 | 0 | 21 / 5 |
| push_up | 56 | 9,933 | 4.2 | 0 | 45 / 11 |
| romanian_deadlift | 14 | 6,543 | 15.7 | 0 | 11 / 3 |
| russian_twist | 13 | 5,494 | 4.8 | 0 | 10 / 3 |
| shoulder_press | 17 | 5,167 | 1.7 | 0 | 14 / 3 |
| squat | 29 | 8,520 | 2.6 | 0 | 23 / 6 |
| t_bar_row | 21 | 7,216 | 1.5 | 0 | 17 / 4 |
| tricep_dips | 20 | 7,379 | 6.5 | 0 | 16 / 4 |
| tricep_pushdown | 50 | 5,915 | 12.1 | 3 | 39 / 8 |
| **total** | **651** | **144,956** | **8.66** | **21** | **506 / 124** |

- [`npy_check_report.json`](npy_check_report.json): 651/651 `relative.npy`, T == JSON frame count for every video,
  no NaN/inf, mid-hip centring and torso scaling OK.
- [`audit_per_video.csv`](audit_per_video.csv): per-video no-pose %, longest gap, multi-person frames.
  77 of 651 videos have > 30% missing frames. plank_7 is 69% of plank's frames (6,840 of 9,887) and has 2,249
  multi-person frames.
- Raw videos: 652. **`decline_bench_press/dbp_4` cannot be opened** (11 usable decline clips).
  **`bench press_12` is truncated**: its header says 150 frames, but only 27 decode. hip_thrust_1-3 and
  romanian_deadlift_1-4 lose 2-6% at the end (header vs decoded, harmless). Sampling interval is 1 for every video.
  FPS is mixed (29.97, 23.98, 25, 30, 24, 60).
- Skeletons v1: MediaPipe `pose_landmarker_full`, `RunningMode.IMAGE`, `num_poses=2`, all confidences 0.5
  (extractor at tag `stage-0-extraction`). Most missing frames are detector misses (re-extraction is Stage 0b).

## Training speed (loader bottleneck, measured)

| measurement | time |
|---|---|
| feeder `__getitem__` | 1.3 ms per sample |
| GPU train step (batch 8) | 91 ms (about 6 s of compute per epoch) |
| 63 batches, `num_workers=0` | 1.6 s |
| 63 batches, `num_workers=4` (as used) | 17.5-18.0 s |
| logged epoch / eval time | 17.5-21.8 s / about 14.5 s |

On Windows, the DataLoader starts 4 new worker processes every epoch and for every eval. That start-up costs about
17 s and is most of the 26-minute run; the GPU is mostly idle. The reference config is **not** changed. A speed fix
(`num_workers=0` or `persistent_workers=True`) will go into a new config or flag in a later stage.

## Scripts

`scripts/eval_stage0_wrapper.py` (loads the checkpoint with `weights_only=False`), `extract_cm.py`,
`stage0_metrics.py`, `top_confusions.py`, `audit_per_video.py`, `check_relative_npy.py`, `build_video_metadata.py`,
`check_dropped_videos.py`, `write_run_metadata.py`.
