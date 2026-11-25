# Stage 10 plan: Fit3D as an out-of-domain test of the 5 frozen final models (PLAN ONLY, not run)

Written 2026-11-22. Nothing has been extracted, run or predicted on Fit3D.
- The only Fit3D access so far was reading file lists, video headers and the camera parameters, plus one frame
  per camera to name the views.
- No retraining. The models are the frozen finals: `results/final_a2` (EfficientGCN), `final_ctrgcn`,
  `final_stgcn`, `final_original` and `final_vjepa2`. Their checkpoint SHA-256 is verified first, as in
  Stage 9.
- The Stage 9 test set is spent and plays no part here.

## 1. Class mapping (fixed now, before any prediction)

**Sources.** Fit3D's exercise labels are its file names. Our class definitions come from what our training
labels contain:
- `barbell_biceps_curl` includes dumbbell and cable curls (YouTube clips `new_curl_db_*`,
  `new_curl_cable_*`);
- `push_up` includes diamond push-ups (`new_pushup_diamond_front_01`);
- `lateral_raise` includes dumbbell raises.

### Mapped: the primary score (6 Fit3D exercises → 5 classes)

| Fit3D exercise | Our class | Note |
|---|---|---|
| `squat` | squat | barbell squat |
| `deadlift` | deadlift | conventional barbell deadlift |
| `pushup` | push_up | |
| `diamond_pushup` | push_up | push-up variant that is in our push_up training data |
| `side_lateral_raise` | lateral_raise | dumbbell lateral raise |
| `dumbbell_biceps_curls` | barbell_biceps_curl | our curl class includes dumbbell curls |

### Close variants: reported separately, never in the primary score (optional)

| Fit3D exercise | Nearest class | Why it is kept out of the primary score |
|---|---|---|
| `dumbbell_hammer_curls` | barbell_biceps_curl | neutral grip; no hammer curls in our training labels |
| `drag_curl` | barbell_biceps_curl | the bar is dragged up the torso and the elbows move back; a different movement path |
| `dumbbell_curl_trifecta` | barbell_biceps_curl | a sequence of three curl styles in one set; mixed |
| `dumbbell_scaptions` | lateral_raise | raise in the scapular plane (about 30° forward), between a front raise and a lateral raise |

### Excluded (not scored)

| Fit3D exercise | Why |
|---|---|
| `barbell_dead_row` | a deadlift and a row combined in each rep; not a pure deadlift |
| `clean_and_press`, `man_maker`, `burpees`, `overhead_extension_thruster` | compound movements containing parts of our classes (squat, push-up, deadlift) mixed with others |
| `barbell_row`, `one_arm_row`, `barbell_shrug`, `dumbbell_high_pulls`, `band_pull_apart`, `overhead_trap_raises`, `w_raise` | pulls, rows or raises that are not in our 10 classes |
| `dumbbell_overhead_shoulder_press`, `neutral_overhead_shoulder_press` | overhead press; not one of our classes |
| `dumbbell_reverse_lunge`, `walk_the_box`, `mule_kick`, `standing_ab_twists` | not one of our classes |
| `warmup_1` … `warmup_19` | no exercise label |

**Classes Fit3D does not contain:** chest_fly_machine, leg_raises, pull_up, tricep_dips and tricep_pushdown.
A prediction of any of these on a mapped clip is always an error, and its rate is reported (§3).

## 2. Inputs

### Data on disk (`<local>/fit3d`, 24 GB)

- **8 "train" subjects** (s03–s05, s07–s11): 4 synchronised cameras at 900×900 px and 50 fps, with rep
  annotations in `rep_ann.json` (6 boundaries giving 5 reps per exercise).
- **3 "test" subjects** (s02, s12, s13): **one camera** per exercise and **no rep annotations**.
- Fit3D's own train/test split does not matter here, because we never train on Fit3D. All 11 subjects are
  used.

### Camera views

These come from the camera parameters and were confirmed on one frame per camera. No camera is a true side
view, so all Fit3D views are front or back at roughly 20–30° to an angle.

| Camera | View | Group |
|---|---|---|
| 60457274, 65906101 | front, about 20–30° off-axis | front-oblique |
| 50591643, 58860488 | back, about 20–30° off-axis | back-oblique |
| The single camera of s02/s12/s13 | back, off-axis | back-oblique (single camera) |

### Clips (fixed rule, no tuning)

- **Main set: 192 clips** = 8 subjects × 4 cameras × 6 exercises.
  - Each clip is trimmed to the annotated rep span: from the first to the last `rep_ann` boundary, about 5
    reps.
  - This matches our dev clips, which are trimmed exercise segments (median 5 s, p90 15 s).
  - The cameras are synchronised, so one span applies to all 4 cameras.
- **Extra set: 18 clips** = 3 subjects × 1 camera × 6 exercises, using the **whole video** because these
  subjects have no rep annotations.
  - It is reported separately and also pooled into an "all 210" line.
  - The untrimmed start and end (standing, set-up) make it harder.

### Skeleton arms (EfficientGCN, CTR-GCN, ST-GCN, original)

- **Frames:** every frame at the native 50 fps, the same rule as our dev data (sampling interval 1). The
  frames are written to `workdir/research/s10_fit3d/frames/`.
- **MediaPipe:** our v2 extractor, `extract_v2_parallel.py` → `extract_all_skeletons.py`, with exactly the
  v2 settings: heavy, IMAGE, confidence 0.5, num_poses 2, second pose stored. The output goes to
  `workdir/research/s10_fit3d/skeletons/`.
- **Extractor check first:** re-extract 2 dev clips with the same command and compare with
  `data/processed/skeletons_v2`. The JSON pose values must be identical; stop if they are not.
- **Window arms:** the same `build_clip` and DataConfig as training. Only the skeleton root changes, and fps
  = 50 from the Fit3D metadata, so the preprocessing resamples to 30 fps as for every dev clip.
- **Original arm:** Ali's `process_video` → `relative.npy` → his reader and feeder (300 → 150 frames).
- **Before opening Fit3D:** the dev rebuild check from Stage 9 is re-run unchanged, so the frozen models
  still reproduce their dev numbers.

### Video arm (V-JEPA 2)

- The same eval-only path as Stage 9 (`vjepa2_features.eval_clip`): 2 segments × 16 frames at frame step 4
  **at the native fps**, 3 spatial views at 256 px, plus the flipped input.
- At 50 fps a segment covers 1.3 s (2.1 s at 30 fps). This follows the rule fixed in Stage 8; it is not
  adapted.
- The frames are read from the trimmed span of the Fit3D mp4 (a new `kind: "fit3d"` source: file +
  first/last frame).

### Options

(a) and (d) exactly as in Stages 7–9.

## 3. Scoring

- **Predictions:** every model predicts over all **10** classes, with nothing masked.
- **Labels:** the 5 mapped classes. A prediction outside them is an error.
- **For each model, option (a)/(d) and set (main 192 / extra 18 / all 210):**
  - accuracy and macro-F1 over the 5 mapped classes;
  - per-class F1 and the confusion matrix (5 true × 10 predicted);
  - **Fit3D-absent prediction rate:** the share of mapped clips predicted as chest_fly_machine, leg_raises,
    pull_up, tricep_dips or tricep_pushdown, overall and per class;
  - **paired difference against EfficientGCN (d)**, and against EfficientGCN under the same option.
- **Bootstrap CIs:** 2,000 resamples, seed 0, **clustered by subject**. The 4 camera views of one subject
  are the same performance, so a clip-level bootstrap would understate the CI. With 8–11 subjects the CIs
  will be wide. A clip-level CI is listed beside it for reference.
- **Breakdowns:**
  - per view: front-oblique, back-oblique, and back single camera;
  - per Fit3D exercise, so that push-up vs diamond push-up shows;
  - per subject.
- **Comparison with dev:** each Fit3D number is set beside the dev (Stages 7/8) and Stage 9 numbers.
- **Close-variant set**, only if you want it (§5): what each model predicts for hammer, drag and trifecta
  curls and for scaptions. This is descriptive only (the share predicted as curl or lateral raise), not part
  of the score.
- **Freeze rule:** no model, option, mapping or clip rule changes after the Fit3D predictions are seen.

## 4. Licence and git

Fit3D is licensed for non-commercial research only.
- **Never in git:** Fit3D videos, frames, skeletons, relative coordinates, V-JEPA 2 features, raw logits or
  per-clip prediction lists. They all stay under `workdir/research/s10_fit3d/`, which is ignored by
  `.git/info/exclude`.
- **In git:** aggregate metrics only (summary, per-class, confusion counts, breakdown tables), the README, the
  mapping (this file) and the code. The tables carry only exercise, class, view and subject IDs (s03 …).
- The README cites Fit3D (Fieraru et al., CVPR 2021) and its licence.

## 5. Time and disk (estimates)

**Frame counts** (from the video headers):

| | Videos | Frames |
|---|---|---|
| Main set, trimmed spans | 192 | about 165k |
| Extra set, whole videos | 18 | about 17k |
| Primary total | 210 | **about 180k** |
| Optional close-variant set | 140 | about 240k untrimmed, about 190k trimmed |

**Time:**

| Step | Primary | With the close-variant set |
|---|---|---|
| Frame dump (CPU) | about 10 min | about 20 min |
| MediaPipe heavy, 6 CPU workers at about 13.6 fps (Stage 0b rate) | **about 3.7 h** | **about 7.6 h** |
| Skeleton build + 4 skeleton arms, (a) + (d) | about 10 min | about 15 min |
| V-JEPA 2 eval features + probe (GPU, can overlap MediaPipe) | about 25 min | about 45 min |
| Dev re-checks + extractor check | about 15 min | about 15 min |
| **Total** | **about 4.5 h** (most of it CPU) | **about 8.5 h** |

**Disk** (D: has 61.8 GB free):

| Item | Primary | With the close-variant set |
|---|---|---|
| Frame JPGs (about 120 KB each at 900 px; temporary) | about 22 GB | about 45 GB |
| Skeleton JSONs (about 12 KB each) | about 2.2 GB | about 4.5 GB |
| V-JEPA 2 eval features (50 MB per clip) | about 10.5 GB | about 17.5 GB |
| **Peak** | **about 35 GB** | **about 67 GB, more than is free** |

The close-variant set therefore needs the frame JPGs deleted after extraction, or the 71.5 GB Stage 8
training-feature cache deleted first. Each deletion needs your OK.

## Addendum (2026-11-23, written before any Fit3D prediction was saved or seen)

**What happened.** The first `predict` run stopped on the Stage 9 guard `assert not ds.dropped_clips` in the window
arms. Three main-set clips have a valid pose in only 19–25% of frames, so no 60-frame window meets the training
rule `min_present = 0.5`:
- `pushup` s09, camera 50591643;
- `diamond_pushup` s11, cameras 60457274 and 65906101.

The run crashed before any logits were written or printed.

**Rule, fixed now:**
- **The window rule is not changed.** A window arm (EfficientGCN, CTR-GCN, ST-GCN) that has no valid window for a
  clip under an option gives the prediction `no_prediction`. This is decided per stride: stride 15 for (a),
  stride 1 for (d).
- **`no_prediction` is scored as an error.** It is a false negative for the true class in accuracy, macro-F1 and
  the confusion matrix. It is reported in its own column (`no_prediction_pct`), separate from the
  Fit3D-absent-class rate.
- **The original and V-JEPA 2 arms are not affected.** They take the whole clip, so they always predict.
- **A reference line `all_predicted`** gives the 210 clips minus every clip that any arm and option fails to
  predict. The primary numbers stay main / extra / all with the errors counted.

This rule can only lower the skeleton arms' scores. It does not change any model, option, mapping or clip.

## Decisions for you

1. **Close-variant set** (hammer, drag and trifecta curls, scaptions): include as descriptive, or skip.
   Default: skip.
2. **Extra set** (3 subjects, single camera, untrimmed): include as a separate line, or skip. Default:
   include.
3. **Frame JPGs:** delete after MediaPipe, with your OK at that point, or keep. Default: keep, which fits
   for the primary set.
