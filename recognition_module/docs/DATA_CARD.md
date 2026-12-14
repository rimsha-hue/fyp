# Data card

What data the recognition models were trained and tested on, how it was processed, and what is **not** in this
repository. No video, frame, skeleton or landmark file of any source is shipped.

## Sources

| Source | Used for | Clips | Licence / owner | Shipped here? |
|---|---|---|---|---|
| **Kaggle "Workout/Exercises Video"** ([kaggle.com/datasets/hasyimabdillah/workoutfitness-video](https://www.kaggle.com/datasets/hasyimabdillah/workoutfitness-video)), uploaded by Hasyim Abdillah; downloaded and prepared for this project by Ali Haider | training (dev) and the held-out test set | our copy: 651 videos in 22 class folders; 359 clips of our 10 classes (291 dev + 68 test) | **CC BY-NC-SA 4.0** (Kaggle metadata, version 5 of 2023-03-10). Its description says the videos are mostly from YouTube plus some recorded by the uploader | **No** (not redistributed; get it from Kaggle) |
| **YouTube clips** (our selection) | training (dev), part of "A2" | 37 | owned by their creators | **No**; only pseudonymous clip names (`new_*`) and IDs (`yt_###`) |
| **Instagram clips** (our selection) | one rejected experiment ("A3"), not in any final model | 45 (deadlift 15, lateral raise 9, squat 21) | owned by their creators | **No**; only IDs (`ig_###`) |
| **Fit3D** (Fieraru et al., CVPR 2021) | out-of-domain evaluation only (Stage 10), never training | 210 (11 subjects) | non-commercial research licence, no redistribution | **No**; only aggregate metrics |

**Added for the final B1 models** (default since `recognition-v1.1`; A2 and the tables below are unchanged): 176 new
training clips = 143 Instagram, 24 CFRep (a research dataset of filmed workouts), 8 from a second Kaggle search and 1 YouTube. With the 328 clips of A2 that is 504. The
clips belong to their creators or dataset owners and are **not shipped**. B1 was tested once on a separate held-out set of
113 clips, also not shipped (`results/final_b1/README.md`).

> **CFRep licence: not confirmed.** We have no record of the terms of the CFRep dataset. Until they are confirmed, the final B1
> weights stay **private** (project members only): do not make the repository or the Release `recognition-v1.1` public, and do
> not pass the files on.

Sources for the counts: `research_record/stage_0_original/README.md` (651 videos), `research_record/stage_1b_class_subset/README.md`
(10 of the 22 classes, chosen on data quality only), `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json`
(dev pool and test list), `research_record/stage_4_new_data_v3/extra_train_manifest_v3.csv` (YouTube and Instagram
clips), `results/stage_10_fit3d/README.md` (Fit3D).

## Classes and clip counts

| Class | Dev: Kaggle | Dev: YouTube | Dev people (subject IDs) | Test (held out) |
|---|---|---|---|---|
| barbell_biceps_curl | 50 | 3 | 20 | 11 |
| chest_fly_machine | 22 | 1 | 13 | 6 |
| deadlift | 27 | 0 | 9 | 5 |
| lateral_raise | 32 | 3 | 8 | 5 |
| leg_raises | 16 | 4 | 10 | 4 |
| pull_up | 20 | 4 | 14 | 6 |
| push_up | 44 | 5 | 18 | 12 |
| squat | 24 | 5 | 13 | 5 |
| tricep_dips | 16 | 5 | 11 | 4 |
| tricep_pushdown | 40 | 7 | 19 | 10 |
| **Total** | **291** | **37** | **129** different subject IDs | **68** (25 subjects) |

Dev counts from the split file + `results/stage_6_sgkf_split/manifest_dev_v3.csv` (`subject_id`). Test counts per
class are the row sums of the saved test confusion matrix `results/stage_9_test/confusion_efficientgcn_d.csv`
(no test file was opened for this card); 25 test subjects from `results/stage_9_test/README.md`.
Camera views of the 291 Kaggle dev clips: front or back 171, side 72, oblique 48 (`manifest_dev_v3.csv`).

**People, not clips, decide the split.** Subject IDs were assigned per person (Stage 1,
`research_record/stage_1_subjects/README.md`); all clips of a person are in one fold, and no test person appears in
dev. The dev pool is split into 5 folds with StratifiedGroupKFold (`research_record/stage_6_sgkf_split/README.md`).

## How skeletons were made

| Step | Setting |
|---|---|
| Frames | every video decoded to JPG frames (`src/pipeline/extract_frames.py`); effective frame rate per clip in the manifest (23.98-30 fps) |
| Pose model | MediaPipe Pose Landmarker **heavy** (`pose_landmarker_heavy`, float16, SHA-256 `64437af8...`), mediapipe **0.10.35** |
| Mode | IMAGE (each frame on its own), `num_poses` 2, detection / presence / tracking confidence 0.5 |
| Person | pose index 0 (MediaPipe's first pose); the quality gate and person tracking were tested and left off (Stage 3) |
| Coordinates | MediaPipe **world** landmarks (metres, centred at the hips) |
| Joints | 19: 16 body joints + nose + two virtual joints (mid-hip, mid-shoulder); no face, no hands |
| Time | resampled to 30 fps; gaps up to 5 frames filled; Savitzky-Golay smoothing; 60-frame (2 s) windows |
| Code | `scripts/extract_v2_parallel.py` -> `src/pipeline/extract_all_skeletons.py` -> `src/pipeline/extract_frame_skeletons.py`; preprocessing `src/research/preprocess.py` |

The same settings are written into every skeleton file (`extraction` block) and checked by the live server at start-up
(`demo_app/backend/pose.py`, `demo_app/config/training_extraction.json`).

## Quality checks (summary)

- **Skeleton v2 vs v1:** the heavy model with 2 poses per frame cut missing frames from 8.7 % to 5.5 %
  (`research_record/SUMMARY_research_pipeline.md`, Stage 0b).
- **Quality gate and person tracking:** checked blind against hand labels; no gain, so off
  (`research_record/stage_3_gate_check/`).
- **Leakage checks:** every YouTube clip was compared with the test and dev clips (similarity scores, duplicate
  footage, watermarks); clips that may show a test or dev person were dropped or given that person's ID
  (`research_record/stage_4_new_data/leakage_check.csv`, `README.md`).
- **Rebuild checks:** before the test run, dev clips rebuilt from the raw skeletons were byte-identical to the
  training cache (`results/stage_9_test/dev_checks_run.json`).

## What is not shipped, and why

| Not shipped | Why |
|---|---|
| Kaggle videos, frames, skeletons | CC BY-NC-SA 4.0 dataset of third-party footage; redistributing derived per-frame data of real people is not ours to do. Download it from Kaggle. |
| YouTube / Instagram videos, frames, skeletons, URLs, channel names | owned by their creators; replaced by pseudonymous IDs (the mapping stays private, outside the repository) |
| Fit3D anything except aggregate metrics | licence: non-commercial research, no redistribution |
| Test logits and per-clip test predictions | the test set is spent; only aggregate test results are kept |
| Label `.pkl` files, `dataset_metadata.csv` | derived from the raw data |

## Getting the data yourself

1. **Kaggle:** download "Workout/Exercises Video" from the link above (Kaggle account needed), put the class folders in
   `data/raw/videos/`, then follow `docs/REPRODUCE.md`. Respect its CC BY-NC-SA 4.0 licence.
2. **Fit3D:** request access on the Fit3D website (fit3d.imar.ro) and accept its licence; then set `FIT3D_ROOT`.
3. **YouTube / Instagram clips:** not available from us. The models can be rebuilt on the Kaggle clips alone, but the
   numbers will differ from ours (A2 includes the 37 YouTube clips).
