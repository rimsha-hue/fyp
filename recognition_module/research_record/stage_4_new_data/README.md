# Stage 4: new training videos (extra training data, test set unchanged)

Rimsha collected 50 new videos (`../dataset/downloaded_videos_new`, plan:
`data/metadata/new_videos_plan.csv` = unchanged copy of `<local>/new_videos_plan.csv`). They are used **only in the
train part of every fold**, switchable with `scripts/train_research.py --extra-train
results/stage_4_new_data/extra_train_manifest.csv` (default off). The split and its test set are unchanged
(test_sha256 9c5a1976..., re-checked).

## Step 1: check (`scripts/check_new_videos.py`, read-only) -> `check/`

- Plan issues (`check/plan_issues.csv`): 2 files without a row, 4 file names used by 2 rows, id N023 used twice,
  3 file names whose view word disagrees with camera_view, 5 empty persons, 1 blank row, 1 row not marked done.
- The notes' trim instructions (9) were applied ("start from 0:56-1:58", "from 0:30", typos "star"/"form").
  N008: the note's 0:56-1:58 lies beyond the 12.97 s file -> whole file used (decision).
- All 50 readable, 24-60 fps; > 60 s: 5 videos; < 8 s: 2.
- Duplicates (`check/duplicates.csv`): tricep_bar_side_01 = tricep_straightbar_side_01 (same file); deadlift
  front/side pairs are one file each with different time segments (kept); 3 visual matches with Kaggle clips:
  curl_barbell_front_01 = curl_45 (dev), chestfly_pecdeck_front_01 = chest fly_22 (dev),
  **legraise_hanging_side_01 = leg raises_7 (TEST)** -> all three excluded.

## Decisions (Rimsha, 2026-11-11) -> `scripts/new_data_resolve.py`, `data/metadata/new_videos_resolved.csv`

N046 -> chestfly_pecdeck_front_02, N026 -> pushup_std_side_02; rows N022/N061 removed; N021 dropped; vbar side
-> new id N062; camera_view from the plan; N008 whole file; dropped as unusable N002, N043, N042, N010 (CGI),
N003, N005; N007 only full-body segments. Identity = channel of the URL (YouTube oEmbed,
`data/metadata/new_videos_channels.csv`); where the plan's person differs, the URL wins (flagged:
N017 yt_014, N025 yt_020, N057 Iconic, N060 yt_037, ...). Same channel = same person;
yt_023 (N029) merged with yt_023 (N030). 40 source videos included.

## Step 2: frames + skeletons

`scripts/extract_new_frames.py`: every frame of the trimmed segment, JPEG 92, frames wider than 1920 px
downscaled to 1920 (disk; widest Kaggle video is 1920) -> `data/processed/frames_new` (46 videos, 43,495 frames;
`data/metadata/video_metadata_new.csv`). Skeletons with the approved v2 settings (heavy, IMAGE, 0.5,
num_poses = 2, second pose stored, settings logged) via `scripts/extract_v2_parallel.py` ->
`data/processed/skeletons_v2_new` (43,495 JSONs, 35 min, 6 workers). Existing skeleton folders verified unchanged
(`skeleton_dirs_fingerprint_{before,after}.json`; the compare in `scripts/fingerprint_dirs.py` was fixed to read
its own output format).

Per video (`quality/per_video.csv`, current gate, pose[0]): worst no-pose + gate-rejected:
pushup_diamond_front 36 % + 19 % (top-down view, end cards), legraise_chair_side 24 %, tricep_vbar_side 26 %
(title/end cards), squat_goblet_side 26 % (end cards), chinup_close_back 18 % + 7 % (reps filmed from behind with
little pose). Overlays of the worst 10: `quality/sheets/` (local).

## Step 3

**Exercise segments** (`scripts/new_data_segments.py`, rule fixed before looking): 1-s smoothed joint speed (torso
lengths/s), active = pose and speed > max(0.25 x p90, 0.15); runs merged across <= 5 s gaps, >= 3 s kept;
segments > 60 s split into equal parts, at most 3 clips per video, same subject. N007: full-body frames only
(0.5 s merge gap) -> 0-5.6 s. Cut times: `segments.csv`; motion plots `motion_plots/` (local).
46 clips from 40 videos (`data/metadata/new_clips.csv`; skeletons copied to `data/processed/skeletons_v2_new_clips`).

**Leakage check + IDs** (`scripts/new_data_subjects.py`; Stage 1 similarity: ResNet-50 person crop + full frame,
mean of cosines; vs every clip of the 10-class split): rules fixed before running: >= 0.80 to a TEST clip or a
matching watermark -> channel excluded; >= 0.80 to a DEV clip or watermark -> that dev ID; else new ID N001.. per
channel (`leakage_check.csv`).

- Excluded (possible test person): **yt_027** (deadlift conv side 0.878, sumo side 0.808 to test subject A076)
  -> all 4 yt_027 deadlift videos.
- Dev persons: yt_025 -> A067 (0.945), yt_014 -> A096 (0.970 + watermark of curl_13),
  yt_015 -> A245 (0.817).
- Near misses to test, checked by eye (different people): pushup_std_side_01 0.789, pushup_wide 0.772,
  pushup_knee 0.771 (all vs A173), tricep_rope_side_02 0.761 (A240).
- New clips whose subject is in a fold's val are dropped from that fold's train (same person): fold 0 -1,
  fold 1 -9 (all yt_025 = A067), fold 4 -1 (`extra_train_summary.json`).

Clips / subject IDs per class, dev before -> dev + extra (`clips_ids_before_after.csv`):

| class | clips | IDs | new clips |
|---|---|---|---|
| barbell_biceps_curl | 50 -> 53 | 17 -> 20 | 3 |
| chest_fly_machine | 22 -> 25 | 13 -> 13 | 3 |
| deadlift | 27 -> 27 | 9 -> 9 | 0 |
| lateral_raise | 32 -> 35 | 5 -> 8 | 3 |
| leg_raises | 16 -> 21 | 6 -> 10 | 5 |
| pull_up | 20 -> 24 | 10 -> 14 | 4 |
| push_up | 44 -> 51 | 13 -> 18 | 7 |
| squat | 24 -> 29 | 8 -> 13 | 5 |
| tricep_dips | 16 -> 21 | 7 -> 11 | 5 |
| tricep_pushdown | 40 -> 47 | 15 -> 19 | 7 |
| total | 291 -> 333 | 102 -> 127 | 42 |

`data/metadata/subjects.csv` gained 42 rows (`data_source = new_extra_train`; backup of the previous file:
`data/metadata/subjects_before_new_data.csv`; old rows verified identical). Not committed.

CPU smoke test (fold 2, `--extra-train`): +42 clips, training windows 2,113 -> 2,906.

## Experiment: A1 without vs with `--extra-train` (`experiment/`, `scripts/compare_arms.py`)

Commit c93fcce, 35 epochs, 5 folds x 2 seeds per arm (20 runs, GPU), validation only (test set closed).
Decision rule (fixed in Stage 2), on the seed mean per fold of last-epoch clip macro-F1: GAIN if better in >= 4/5
folds AND mean difference > sd of the per-fold differences.

| fold | A1 | A1 + new data | diff | extra clips used | window gap A1 / +new |
|---|---|---|---|---|---|
| 0 | 0.930 | 0.943 | +0.013 | 41 | 0.092 / 0.077 |
| 1 | 0.763 | 0.817 | +0.054 | 33 (9 dropped) | 0.191 / 0.200 |
| 2 | 0.868 | 0.907 | +0.039 | 42 | 0.148 / 0.163 |
| 3 | 0.960 | 0.908 | -0.053 | 42 | 0.107 / 0.088 |
| 4 | 0.897 | 0.902 | +0.006 | 41 | 0.145 / 0.080 |
| mean | 0.884 +/- 0.076 | 0.895 +/- 0.047 | +0.012 (sd 0.041) | | |

Better in 4/5 folds, but mean diff 0.012 < sd 0.041 -> **NOT WORSE (no clear gain)**. Mean seed sd per fold 0.021.

Per-class F1 (mean over folds x seeds), focus classes: **squat 0.676 -> 0.859** (fold 1: 0.00 -> 0.45),
lateral_raise 0.939 -> 0.922, leg_raises 0.913 -> 0.922, **deadlift 0.943 -> 0.849**. Others: curl +0.049,
tricep_pushdown +0.066, chest_fly +0.031, tricep_dips -0.097, pull_up -0.019, push_up +0.001.

Anomaly (reported, not fixed): with the new data, 6 deadlift val clips (summed over folds x seeds) are predicted
tricep_dips (0 for A1); this drives deadlift and tricep_dips F1 down and fold 3's -0.053. Deadlift got no new
clips (yt_027 excluded) while tricep_dips got 5.

Fold 1 (loses the 9 yt_025 clips): 0.763 -> 0.817; squat_18 / squat_19 still wrong in both arms, squat_17
fixed by the new data.

## Diagnosis: deadlift -> tricep_dips (`diagnose_deadlift_dips/`, `scripts/diagnose_confusion.py`, CPU, no training)

The 6 errors are 4 clips of 2 subjects: deadlift_16, deadlift_18 (A079, front, fold 2 seed 0) and deadlift_6,
deadlift_9 (A077, oblique, fold 3, both seeds). A1 (same fold and seed) gives them P(deadlift) 0.71-0.996; arm B
gives them P(dips) 0.75-0.96 (`wrong_clips_summary.csv`).

Nearest training windows (the run's own last.pt; train windows unmirrored + mirrored):
- Model feature space (cosine): most nearest dips windows are **Kaggle** dips_1 / dips_2 (A222, in train in both
  arms) and dips_3; new clips: bench_front_01_c2 (yt_025) is #1 for deadlift_16; parallel_side_01 is in the
  top 3 for A077. Top-k hits: dips_2 54, dips_1 47, new bench_front_c2 44, new parallel_side 30, new bench_front_c1 12.
- Model-free pose space (joint mean / std / speed): A077's nearest dips clip is **new_dips_parallel_side_01**
  (#2-#3 among all train clips; 78 of the dips hits); for A079 the nearest dips are the two yt_025 bench-front
  clips, but deadlift clips are nearer (#1).

New dips clips checked by eye (`sheets/`, local) and pose stats (`pose_stats*.csv`):

| clip | label | variation | view | pose | note |
|---|---|---|---|---|---|
| parallel_side_01 | correct | parallel bars | side | good | upright straight body, like a deadlift lockout; dark title card at start / end |
| assisted_parallel_side_01 | correct | assisted machine | side | ok | first frame rejected; last frame walks off |
| bench_side_01 | correct | bench | side | good | |
| bench_front_01_c1 (yt_025) | correct | bench | front | ok | **first ~340 frames (11 s) are a talking close-up, not exercise** |
| bench_front_01_c2 (yt_025) | correct | bench | front | ok | **ends with a talking close-up** |

No wrong labels. Wrist / shoulder vertical-motion ratio (dips: hands still): Kaggle dips median 0.38, new dips
0.83 (yt_025 1.67-2.07), deadlift 1.05; the new dips are closer to deadlift on this cue. The Kaggle nearest
dips (dips_1 / dips_2) also contain walking / standing frames.

Training windows per class (`train_windows_per_class_fold.csv`): deadlift is the only class without new
clips; its share of train windows falls from 7.0 % to 5.2 % (fold mean) and it is now the smallest class in
every fold (112-164 windows vs 307-354 for tricep_dips).

## Data fix v2 (no training): IDs, note times, non-exercise segments

The experiment above used v1 data. v2 replaces it: `--extra-train results/stage_4_new_data/v2/extra_train_manifest.csv
--extra-skeletons-root data/processed/skeletons_v2_new_clips_v2`. v1 files are kept unchanged.

**1. Subject IDs.** The bug: "same channel = same person". Only the chest-fly video matched A067 (0.945); the
other yt_025 videos inherited A067 from the channel. Every URL was re-checked with YouTube oEmbed:
N032, N041, N046, N052 and N059 are all yt_025 uploads (N059 = "yt_025_source"; the plan's
person field is empty for N052 / N059, yt_025 for N032 / N041 / N046). Checked by eye
(`v2/identity_review.csv`) and by frame-level footage comparison (`scripts/new_data_footage_dups.py`,
`footage_dups.csv`, every new clip vs every dev AND test clip):

| plan | video | channel | old ID | check | new ID |
|---|---|---|---|---|---|
| N046 | chestfly_pecdeck_front_02 | yt_025 | A067 | c3 = the footage of chest fly machine_8..13 (A067) | A067; c3 dropped (duplicate) |
| N041 | latraise_db_front_02 | yt_025 | A067 | same man as N046 by eye | A067 |
| N032 | chinup_close_back_01 | yt_025 | A067 | same man as N046 by eye | A067 |
| N052 | legraise_lying_side_01 | yt_025 | A067 | different person (woman, red top) | **N026** |
| N059 | dips_bench_front_01 | yt_025 | A067 | different person (woman, pink top) | **N027** |
| N017 | tricep_rope_front_01 | yt_014 | A096 | = the footage of tricep pushdown_43 (dev) | **dropped (duplicate)** |
| N019 | tricep_rope_side_02 | yt_015 | A245 | sim 0.817, no shared footage; person uncertain by eye | A245 kept (conservative) |

No new clip shares footage with a TEST clip. `scripts/new_data_subjects.py --identity` applies the dev rule per
person (test rule still per channel); other N numbers unchanged. Per-fold drops (same person in val): fold 0
rope_side_02 (A245); fold 1 the three A067 clips (was 9); folds 2-4 none (fold 4 was 1).

**2. Notes win** (`scripts/new_data_recut.py`, `recut/note_cuts.csv`; times frame-exact):

| plan | file | note | cut before | cut after | frames before -> after |
|---|---|---|---|---|---|
| N008 | squat_smith_front_01 | 0:56-1:58 | 0.00-12.97 | 0.00-12.97 (note beyond the 12.97 s file; decision) | 388 -> 388 |
| N017 | tricep_rope_front_01 | 0:42-0:58 | 42.00-58.00 | dropped (duplicate footage) | 384 -> 0 |
| N019 | tricep_rope_side_02 | from 0:30 | 30.36-57.12 | 30.00-57.12 | 669 -> 678 |
| N032 | chinup_close_back_01 | from 0:28 | 28.13-53.35 | 28.00-52.00 (no end in the note; talking after 52 s) | 756 -> 719 |
| N044 | latraise_cable_front_01 | from 0:21 | 21.00-32.55 | 21.00-32.55 | 693 -> 693 |
| N035/36/38/39 | yt_027 deadlifts | | | re-cut to the notes, still excluded (test person) | |

**3. Non-exercise footage inside the cuts.** The pose-based close-up rule (face filling the frame + low motion)
missed the talking presenters (they gesture; ear width ~0.085 of the frame), so every clip was looked at
(1-fps strips of start / middle / end); reviewed cuts with reasons in `recut/manual_cuts.csv`, plus automatic
trimming of no-pose frames at clip edges and splitting at inner no-pose runs >= 2 s:

| plan | video | before (s) | after (s) | removed |
|---|---|---|---|---|
| N059 | dips_bench_front_01 | 5.27-55.59; 61.66-106.37 | 18.00-55.59; 61.66-92.00 | logo, talking close-up 6-15 s, talking seated 93-106 s |
| N041 | latraise_db_front_02 | 5.27-52.99 | 28.00-50.50 | logo, talking 6-27 s, putting dumbbells down |
| N046 | chestfly_pecdeck_front_02 | 5.27-16.62; 22.99-32.63; 37.90-68.64 | 27.50-32.63 | c1 talking close-up; standing beside machine explaining; c3 duplicate |
| N052 | legraise_lying_side_01 | 5.27-38.71; 38.71-72.17 | 15.00-72.20 (one clip) | logo, seated talking 6-12 s, lying down |
| N025 | pushup_std_side_01 | 90.99-122.09; 140.24-155.76; 201.10-213.75 | 90.99-122.09 | c2 title card + close-up of the back; c3 SUBSCRIBE end screen |
| N014 | curl_db_front_01 | 0.00-27.83 | 10.00-27.83 | talking to the camera 0-3 s, walking to the rack 4-9 s |
| N055 | dips_parallel_side_01 | 5.29-29.12 | 6.00-28.50 | dark title / end card |
| N018 | tricep_bar_side_01 | 0.00-15.84 | 0.00-9.16; 11.40-15.84 | close-up of the arm (no pose) |

Not cut (judged exercise or setup, not talking / cards): N004, N026 and N057 setup / walking at the edges, N028
text overlays over the exercise, N007 drawn graphics (earlier decision), fades <= 8 frames.

Result: 46 -> 41 clips, 30,859 -> 26,134 frames; 37 clips for --extra-train (4 yt_027 excluded); skeletons
copied (renumbered) to `data/processed/skeletons_v2_new_clips_v2`. `subjects.csv` = the 652 old rows (verified
identical) + 37 new rows; previous version kept as `data/metadata/subjects_stage4_v1.csv` (local, not committed).
split.json unchanged (sha256 125a905a..., test_sha256 9c5a1976...). CPU smoke test fold 2: +37 extra clips,
2,776 train windows (v1: 42 clips, 2,906 windows).

Clips / people per class, dev -> dev + extra (`v2/clips_ids_before_after.csv`):

| class | clips | people | new clips |
|---|---|---|---|
| barbell_biceps_curl | 50 -> 53 | 17 -> 20 | 3 |
| chest_fly_machine | 22 -> 23 | 13 -> 13 | 1 |
| deadlift | 27 -> 27 | 9 -> 9 | 0 |
| lateral_raise | 32 -> 35 | 5 -> 8 | 3 |
| leg_raises | 16 -> 20 | 6 -> 10 | 4 |
| pull_up | 20 -> 24 | 10 -> 14 | 4 |
| push_up | 44 -> 49 | 13 -> 18 | 5 |
| squat | 24 -> 29 | 8 -> 13 | 5 |
| tricep_dips | 16 -> 21 | 7 -> 11 | 5 |
| tricep_pushdown | 40 -> 47 | 15 -> 19 | 7 |
| total | 291 -> 328 | 102 -> 129 | 37 |

Open: yt_004 (N017: squat_barbell_side_01 + tricep_bar_side_01) shares one ID but looks like two different
women (harmless for leakage; only the people count).


## Experiment v2 (cleaned data): new data vs new data + balanced sampler

20 runs at 91a5f31 (training code unchanged since c93fcce), 5 folds x 2 seeds, 35 epochs, no gate:
(a) `s4v2_new` = A1 + `--extra-train v2/extra_train_manifest.csv --extra-skeletons-root
data/processed/skeletons_v2_new_clips_v2`; (b) `s4v2_bal` = (a) + `--imbalance balanced_sampler`. A1 =
the existing `s4_base` runs. Validation only; test not evaluated. Decision rule unchanged (last-epoch clip
macro-F1, seed mean per fold; GAIN = better in >= 4/5 folds and mean diff > sd of diffs). Outputs:
`experiment_v2/{bal_vs_new,new_vs_A1,bal_vs_A1}/` (`scripts/compare_arms.py`, now also writes
`errors_deadlift_to_tricep_dips.csv`).

Per-fold clip macro-F1 (seed mean):

| fold | A1 | (a) new v2 | (b) new v2 + bal | (b)-(a) |
|---|---|---|---|---|
| 0 | 0.9296 | 0.9347 | 0.9427 | +0.0079 |
| 1 | 0.7628 | 0.8409 | 0.7997 | -0.0412 |
| 2 | 0.8683 | 0.9215 | 0.9212 | -0.0003 |
| 3 | 0.9601 | 0.9007 | 0.9687 | +0.0680 |
| 4 | 0.8967 | 0.9220 | 0.9194 | -0.0026 |
| mean +/- sd | 0.8835 +/- 0.0758 | 0.9040 +/- 0.0373 | 0.9103 +/- 0.0650 | +0.0064 (sd 0.0394) |

Verdicts:
- (b) vs (a) (the planned decision): better 2/5, worse 3/5, diff +0.0064 < sd 0.0394 -> NOT WORSE (no clear
  gain). The balanced sampler does not earn a place by the rule.
- (a) vs A1: better 4/5, diff +0.0205 < sd 0.0525 -> NOT WORSE (no clear gain) (v1 data: +0.0118, sd 0.0408).
  Fold 3 is the loss: (a) seed 0 = 0.833, seed 1 = 0.969 (seed noise; mean seed sd 0.03).
- (b) vs A1: better 5/5, diff +0.0268 > sd 0.0181 -> GAIN by the rule. Caveat: this was a secondary
  comparison (3 comparisons on the same folds), and (b) is not distinguishable from (a), so read it as "new
  data, with or without balancing, is consistently >= A1", not as proof that the sampler helps.

Per-class F1 (mean over folds x seeds; `*/per_class_f1.csv`):

| class | A1 | (a) | (b) |
|---|---|---|---|
| barbell_biceps_curl | 0.790 | 0.860 | 0.881 |
| chest_fly_machine | 0.912 | 0.924 | 0.950 |
| deadlift | 0.943 | 0.897 | 0.896 |
| lateral_raise | 0.939 | 0.940 | 0.937 |
| leg_raises | 0.913 | 0.900 | 0.913 |
| pull_up | 0.964 | 0.919 | 0.956 |
| push_up | 0.977 | 0.982 | 0.972 |
| squat | 0.677 | 0.816 | 0.825 |
| tricep_dips | 0.916 | 0.899 | 0.866 |
| tricep_pushdown | 0.807 | 0.903 | 0.908 |

deadlift -> tricep_dips val errors (clips, summed over 2 seeds): A1 0; v1 new data 6; (a) 4 (fold 2 seed 1:
deadlift_16, _18; fold 3 seed 0: deadlift_6, _9 - the same clips as the v1 diagnosis); (b) 3 (fold 2: deadlift_18
both seeds, deadlift_19 seed 0). The cleaning reduced but did not remove the confusion; deadlift F1 is still
~0.05 below A1, and tricep_dips F1 drops further with (b).

Train/val gap (window level, mean of 10 runs): train acc ~0.999 in all arms; val window top-1 A1 0.863,
(a) 0.879, (b) 0.881; gap A1 0.137, (a) 0.120, (b) 0.119.

### Decision (Rimsha, 2026-11-11)

- **A2 = (a) "A1 + new data v2, no sampler" is the new baseline** (ledger row 7; runs
  `workdir/research/s4v2_new_s{seed}_f{fold}`; pooled out-of-fold per seed in `a2_baseline/seed{0,1}/`).
- The balanced sampler is dropped (no clear gain over A2).
- Naming: "A2" now means this baseline. The old planned ablations in `../stage_2_ablations/README.md` are
  renamed "plan-A2".."plan-A6"; the `A2`-`A6` labels in the `train_research.py` help text are those old plan
  labels (a comment there says so).

### Known weakness: deadlift <-> tricep_dips

Deadlift is the only class with **no new clips** (the yt_027 deadlift videos were excluded as possible test
persons), while tricep_dips gained 5 clips. With A2, deadlift F1 falls from 0.943 (A1) to 0.897, and 4
deadlift val clips are predicted as tricep_dips (A1: 0). These are the same clips the v1 diagnosis found
(deadlift_16/18, A079, fold 2; deadlift_6/9, A077, fold 3). Planned fix (future): add more deadlift videos
from new, non-yt_027 sources (new people, checked against the test set as before), then re-test against A2.
