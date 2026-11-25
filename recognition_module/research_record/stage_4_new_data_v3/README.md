# New data v3, part 1: Instagram batch (2026-11-20; test set unchanged; trained as A3, see "Training")

42 Instagram videos (`<local>/new_vidoes_3_exercises`: deadlift 12, lateral_raise 9, squat 21), checked by
`<local>/instagram_clips_verdicts_2026-11-20.md`. Same pipeline as the 2026-11-11 YouTube batch
(`../stage_4_new_data/README.md`); the exact commands are in the scripts' docstrings ("Instagram batch").

## Decisions (Rimsha, 2026-11-20)
- Keep all clips, including the report's "drop" ones (deadlift_11 crowd, squat_20 head cut off): real-gym noise.
- front_raise_06 excluded (Rimsha removed the file); lateral_raise_06_DdEy6JeCJ_7 is a lateral raise (side view, confirmed).
- squat_18: only the first rep 0-3 s (the 3-10 s held pose is not squat motion); segments not joined.
- Variants and identity from the report: deadlift_02 = deadlift_12 (one ID); squat_10 / squat_11 one ID (conservative).
  Max 2 source videos per person; parts of one video share its ID; at most 3 parts per video.
- No RDL among the deadlifts (all barbell conventional).

## Steps and outputs
| step | script | output |
|---|---|---|
| plan / persons | (hand-built from the report) | `data/metadata/new_videos_plan_ig.csv`, `new_videos_channels_ig.csv` |
| check | `check_new_videos.py` | `check/` (all 42 readable, 24-30 fps; no duplicates within the batch or vs Kaggle by thumbnail) |
| resolve | `new_data_resolve.py` | `data/metadata/new_videos_resolved_ig.csv` (42 included) |
| frames | `extract_new_frames.py` | `data/processed/frames_new_v3` (whole files, 28,590 frames) |
| skeletons | `extract_v2_parallel.py` heavy / IMAGE / 0.5 / num_poses 2 | `data/processed/skeletons_v2_new_v3` (68 min, 3 workers); old skeleton folders unchanged (`skeleton_dirs_fingerprint_*.json`) |
| motion cut | `new_data_segments.py` (fallback only) | `segments.csv`, `data/metadata/new_clips_v3_motion.csv` |
| reviewed cuts | `new_data_recut.py` + `recut/manual_cuts.csv` (27 report trim times) | `data/metadata/new_clips_v3.csv`, `data/processed/skeletons_v2_new_v3_clips` (45 clips, 22,580 frames) |
| quality | `new_data_quality.py` | `quality/per_video.csv`, `quality/sheets/` |
| crowd test | `new_data_crowd_selection.py` | `crowd_selection/` |
| duplicate footage | `new_data_footage_dups.py` | `footage_dups.csv` (0 duplicates; nearest 15.0 vs threshold 5) |
| IDs + leakage | `new_data_subjects.py --id-start 28` | `leakage_check.csv`, `extra_train_manifest.csv`, N028-N067; `subjects.csv` 689 -> 734 rows (backup `subjects_before_ig.csv`) |
| combine | `new_data_combine.py` | `extra_train_manifest_v3.csv` (37 YouTube v2 + 45 Instagram = 82) + `data/processed/skeletons_v2_new_v3_train` |

Script fixes: `new_data_subjects.py` appends (it used to drop every `new_` row); `new_data_recut.py` applies a
reviewed cut also to a video the motion cut dropped (squat_21); `new_data_segments.py` / `new_data_recut.py`
take `--frames` (the frames root was hard-coded).

## Crowd test: pose[0] vs tracks (measured on the first cut, before the deadlift_05 re-cut; rule fixed before looking: tracks only if right on >= 80 % of judged
disagreement frames and disagreements >= 5 % of frames)
Disagreements on 1,268 / 5,698 frames (22 %), but 1,200 are tracks DROPPING the person, mostly in
single-person frames (track breaks on fast lockouts). Judged 79 frames (`crowd_selection_judged.csv`):
pose[0] right 54, tracks right 24, unclear 1. Tracks wins only on deadlift_11 (pose[0] lands on a standing
bystander on ~94 of 1,438 frames, 6.5 %); on deadlift_03/05/06 it throws away the lifter.
**Decision: pose[0] kept**, with one manual exception, deadlift_11 (see Fixes, 2). squat_09, squat_21 (cut before the second person), lateral_raise_07 and
deadlift_09: no disagreement.

## Leakage
Highest similarity to a TEST person 0.759 (squat_04 vs A240) < 0.80; no watermark hit; no dev-person match;
test_sha256 unchanged (9c5a1976...); no new clip is dropped from any fold.

## Clips / people per class (dev + extra), A2 (YouTube v2) -> v3
| class | clips | people | new Instagram clips |
|---|---|---|---|
| deadlift | 27 -> 42 | 9 -> 20 | 15 (12 videos) |
| lateral_raise | 35 -> 44 | 8 -> 17 | 9 |
| squat | 29 -> 50 | 13 -> 33 | 21 |
| all 10 classes | 328 -> 373 | 129 -> 169 | 45 |

## Fixes after review (Rimsha, 2026-11-20)
1. **deadlift_05 re-cut at the real camera cuts** 7.70 / 14.40 / 20.13 s (frame difference; the report's
   ~7.5 / 14 / 20.5 s were a few frames off, so c2 started with 6 frames of the previous angle). The 3 longest
   of the 4 angle parts are kept: c1 0.00-7.70, c2 7.70-14.40, c3 20.13-25.97 (14.40-20.13, 5.73 s, dropped).
   Rebuilt with `new_data_recut.py --write --only ...`; 22,580 -> 22,572 frames.
2. **deadlift_11: manual per-clip exception, tracked person stored as pose[0]**
   (`scripts/new_data_bake_selection.py`; JSONs carry `selection_override`). Reason: a standing bystander
   sits under pose[0] in ~6.5 % of its frames. c1: 48 frames swapped to the lifter, 30 frames set to no pose
   (only the bystander was detected; his pose kept under `dropped_poses`); c2: 6 swapped, 10 set to no pose.
   Manifests: column `selection` = `tracks (baked)` and a `flags` note for these 2 clips; **every other clip
   stays pose[0]**. Check: pose[0] now equals the tracked person on every frame of both clips.
3. Re-checked: both rebuilt videos' clips valid (no-pose 0-8 %), frame counts match the manifests, the copies
   in `skeletons_v2_new_v3_train` are identical, subjects.csv 734 rows (45 replaced, 0 added), no test person,
   test_sha256 unchanged (9c5a1976...).

## Training: A2 vs A2 + v3 (2026-11-20, validation only, test closed)

Only `--extra-train extra_train_manifest_v3.csv --extra-skeletons-root data/processed/skeletons_v2_new_v3_train`
changed (82 extra clips instead of 37); same folds, seeds, 35 epochs, GPU, no noise/drop/rotation, pose[0], gate
off. A2 runs reused. CPU smoke test (fold 2: 230 + 82 extra clips, 3,548 windows) first. Launcher `run_v3.ps1`,
log `v3_runs.log` (10/10 exit 0), runs `workdir/research/s4v3_new_s{seed}_f{fold}`, results `v3_vs_A2/`.
Same-person drops as A2 (fold 0: 1, fold 1: 3, all YouTube clips); no Instagram clip dropped.

**Decision rule fixed before the runs (Rimsha):** adopt v3 if mean macro-F1 >= A2 - 0.005 AND no class drops
by > 0.05 F1.

| fold | A2 | A2 + v3 | diff |
|---|---|---|---|
| 0 | 0.9347 | 0.9224 | -0.0124 |
| 1 | 0.8409 | 0.7801 | -0.0608 |
| 2 | 0.9215 | 0.8958 | -0.0256 |
| 3 | 0.9007 | 0.9588 | +0.0581 |
| 4 | 0.9220 | 0.9614 | +0.0394 |
| mean +/- sd | 0.9040 +/- 0.0373 | 0.9037 +/- 0.0742 | -0.0003 (sd 0.0486) |

| criterion | needed | result | pass |
|---|---|---|---|
| mean macro-F1 | >= 0.8990 | 0.9037 | yes |
| largest class drop | <= 0.05 | tricep_dips -0.044 | yes |

**Decision: adopt v3 (new base A3 = A2 + v3 data).** Stage 5 rule for reference: better 2/5 -> NOT WORSE (no
clear gain). Seed sd per fold (mean) 0.032.

Focus classes (F1, mean over folds x seeds; per fold 0-4):
| class | A2 | v3 | diff | per fold A2 | per fold v3 |
|---|---|---|---|---|---|
| deadlift | 0.897 | 0.912 | +0.016 | 1.00 / 0.86 / 0.94 / 0.83 / 0.86 | 1.00 / 0.71 / 0.98 / 0.94 / 0.93 |
| squat | 0.816 | 0.800 | -0.017 | 1.00 / 0.50 / 0.90 / 0.83 / 0.85 | 1.00 / 0.25 / 0.80 / 1.00 / 0.94 |
| lateral_raise | 0.940 | 0.943 | +0.003 | - / 0.87 / 0.92 / 1.00 / 0.97 | - / 0.87 / 0.93 / 1.00 / 0.97 |

(lateral_raise has no val clip in fold 0, so its mean is over 8 runs.) Other classes: pull_up +0.025, chest fly
+0.019, leg_raises +0.013, pushdown +0.001, push_up -0.005, curl -0.011, tricep_dips -0.044.

Confusion (summed over 10 runs): clip errors 50 -> 45. deadlift -> tricep_dips 4 -> 1 and leg_raises -> squat
3 -> 0; but tricep_dips -> deadlift 2 -> 4 and curl -> squat 0 -> 3. Train-val gap (window) 0.120 -> 0.112,
val window top-1 0.879 -> 0.887.

Fold 1 (the loss) has only 3 squat, 3 dips and 3 deadlift val clips: tricep dips_4 -> deadlift (both seeds),
squat_17 -> lateral_raise (seed 1) and tricep pushdown_32 -> deadlift (seed 1) are new errors; squat_18/19 ->
lateral_raise and tricep dips_3 -> deadlift were already wrong in A2. Squat F1 sd across runs grows 0.21 -> 0.32
because of this fold, while folds 3-4 gain.

## Open
- deadlift_05_c1: the quality gate rejects 41.6 % of its frames, all as "tiny" (front close-up camera far
  away, torso below the minimum). The gate is off in A2 (`--quality-gate` not used), so training is not affected.
- squat_20 no-pose 31 %, lateral_raise_04 no-pose 15 % + gate-rejected 13 % (kept as noise, all clips valid).
