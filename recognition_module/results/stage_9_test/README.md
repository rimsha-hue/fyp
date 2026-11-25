# Stage 9: single test evaluation of the 5 frozen arms

This is the one and only use of the held-out test set: `split_dev_sgkf_v3_no_instagram.json`, 68 clips, hash
9c5a1976.
- It was run on 2026-11-22 and opened once, at 17:03:05, by run `stage9_final_5arms_20261122_165921`.
- The guard log is `../stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram_test_access.json`. Further
  details are in `test_access_log.md`.
- It followed `TEST_PLAN.md`, which was committed before the run.
- No model, option, checkpoint or setting was changed after the results were seen. Nothing will be re-run on
  test.

## What was evaluated

- **Models.** The frozen final checkpoints of each arm, trained on all 328 A2 dev clips with seeds 0 and 1
  and the last epoch kept: `results/final_a2` (EfficientGCN), `final_ctrgcn`, `final_stgcn`,
  `final_original` and `final_vjepa2`.
  - All 10 SHA-256 values were verified before the opening.
  - Options (a) and (d) are defined exactly as on dev (Stages 7/8).
- **Decision rule, fixed before the run.** EfficientGCN (d) is the adopted model, so its test number is the
  headline. The other arms are comparisons only.
- **Checks before opening**, run in the same process (`dev_checks_run.json`), all passed:
  - 20/20 dev clips rebuilt from `skeletons_v2` were identical to the window-arm training cache;
  - 20/20 relative coordinates and model tensors for the original arm were identical;
  - the V-JEPA 2 eval features of 10 dev clips matched the cache exactly (max |diff| 0), with the same
    probe predictions;
  - the 10 dev scores re-computed from saved predictions reproduced Stages 7/8.
- **A full dress rehearsal came first.** The whole post-opening path was run on 68 dev clips, with the guard
  patched and no test access. It finished without error, and the models classified those clips (all training
  data) perfectly.
- **Inputs.** All 68 test videos were found and verified (56 by SHA-256, 12 by unique file name plus frame
  count), so no clip was dropped or missing.
- **Scoring.** Clip-level macro-F1 with 95% bootstrap CIs (2,000 resamples over clips, seed 0), and paired
  bootstrap differences on the same clips.

## Results (68 test clips)

Notes on the columns:
- **(a)** is the mean of the two seeds; brackets give each seed's own CI.
- **(d)** is one 2-seed ensemble, with its CI.
- **Δ** is the paired difference against EfficientGCN under the same option.
- **Dev** is the pooled out-of-fold dev number from Stages 7/8 (328 clips).

| Arm | Test (a) macro-F1 (per-seed CI) | Test (a) accuracy | Test (d) macro-F1 [CI] | Test (d) accuracy | Dev (d) | Test − dev, (d) | (d) Δ vs EffGCN (d) [CI] | Errors (a) / (d) |
|---|---|---|---|---|---|---|---|---|
| **EfficientGCN (adopted)** | 0.882 (s0 [0.785, 0.958], s1 [0.765, 0.936]) | 0.868 | **0.891** [0.800, 0.950] | 0.868 | 0.935 | −0.045 | n/a | 9 / 9 |
| CTR-GCN | 0.881 (s0 [0.751, 0.931], s1 [0.807, 0.966]) | 0.875 | 0.878 [0.779, 0.944] | 0.868 | 0.933 | −0.055 | −0.013 [−0.085, +0.052] | 8.5 / 9 |
| ST-GCN | 0.798 (s0 [0.654, 0.862], s1 [0.721, 0.900]) | 0.794 | 0.813 [0.712, 0.889] | 0.809 | 0.893 | −0.080 | −0.077 [−0.168, +0.012] | 14 / 13 |
| Original setup | 0.823 (s0 [0.700, 0.892], s1 [0.712, 0.912]) | 0.816 | 0.908 [0.834, 0.958] | 0.882 | 0.924 | −0.016 | +0.017 [−0.030, +0.080] | 12.5 / 8 |
| V-JEPA 2 (video) | **1.000** (both seeds 68/68) | 1.000 | **1.000** [1.000, 1.000] | 1.000 | 0.941 | +0.059 | **+0.110 [+0.050, +0.200]** | 0 / 0 |

**Option (a) against EfficientGCN (d):**

| Arm | Δ [CI] |
|---|---|
| EfficientGCN | −0.009 [−0.060, +0.032] |
| CTR-GCN | −0.010 [−0.080, +0.056] |
| ST-GCN | **−0.092 [−0.174, −0.019]** |
| Original setup | −0.068 [−0.152, +0.007] |
| V-JEPA 2 | +0.110 [+0.050, +0.200] |

**Deadlift false positives** (non-deadlift clips predicted as deadlift):
- Clips: 0% for every arm and option, except the original setup under (a), at 1.59%.
- Windows, (a) / (d): EfficientGCN 0.39% / 0.56%, CTR-GCN 0.10% / 0.00%, ST-GCN 0.29% / 0.26%.

### Per-class F1 (test)

| Class | EffGCN a | EffGCN d | CTR a | CTR d | ST a | ST d | Orig a | Orig d | V-JEPA2 a | V-JEPA2 d |
|---|---|---|---|---|---|---|---|---|---|---|
| barbell_biceps_curl | 0.579 | 0.533 | 0.742 | 0.706 | 0.429 | 0.308 | 0.429 | 0.533 | 1.000 | 1.000 |
| chest_fly_machine | 0.855 | 0.833 | 0.700 | 0.800 | 0.633 | 0.667 | 0.845 | 1.000 | 1.000 | 1.000 |
| deadlift | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.855 | 1.000 | 1.000 | 1.000 |
| lateral_raise | 0.871 | 0.909 | 0.833 | 0.833 | 0.769 | 0.769 | 0.944 | 1.000 | 1.000 | 1.000 |
| leg_raises | 0.873 | 1.000 | 1.000 | 1.000 | 0.900 | 0.889 | 1.000 | 1.000 | 1.000 | 1.000 |
| pull_up | 1.000 | 1.000 | 0.962 | 1.000 | 0.900 | 0.909 | 0.857 | 0.923 | 1.000 | 1.000 |
| push_up | 0.980 | 1.000 | 1.000 | 1.000 | 0.935 | 0.960 | 0.980 | 0.960 | 1.000 | 1.000 |
| squat | 0.944 | 0.889 | 0.889 | 0.889 | 0.717 | 1.000 | 0.730 | 0.889 | 1.000 | 1.000 |
| tricep_dips | 0.944 | 1.000 | 0.889 | 0.800 | 0.944 | 0.889 | 0.873 | 1.000 | 1.000 | 1.000 |
| tricep_pushdown | 0.770 | 0.741 | 0.792 | 0.750 | 0.755 | 0.741 | 0.717 | 0.769 | 1.000 | 1.000 |

The confusion matrices are in `confusion_<arm>_<option>.csv`. Under (a), the counts cover both seeds'
predictions.

### Where the errors are (option d)

**Barbell curls.** Most skeleton-model errors are barbell curls predicted as tricep pushdown.
- EfficientGCN (d) gets 7 of its 9 errors here: curl_18, _19, _21, _22, _27, _28 and _29, all filmed side or
  oblique.
- Its other 2 errors are chest fly machine_15 (→ lateral raise) and squat_22 (→ chest fly machine).
- The four skeleton arms share many errors (`error_overlap_d.csv`). EfficientGCN and ST-GCN share 8, and
  EfficientGCN and CTR-GCN share 6.
- The full list of clips any arm gets wrong is in `errors_d.csv`.

**By camera view, option (d) accuracy** (`camera_view_d.csv`):

| Arm | Front / back (22) | Oblique (25) | Side (21) |
|---|---|---|---|
| EfficientGCN | 0.955 | 0.880 | **0.762** |
| CTR-GCN | 0.909 | 0.840 | 0.857 |
| ST-GCN | 0.955 | 0.720 | 0.762 |
| Original setup | 0.955 | 0.920 | 0.762 |
| V-JEPA 2 | 1.000 | 1.000 | 1.000 |

- Side views are the weak point for the skeleton models.
- A YouTube-vs-dev breakdown is not possible, because none of the 68 test clips is a YouTube clip.

## Reading

1. **Headline: EfficientGCN (d) has test macro-F1 0.891 [0.800, 0.950] and accuracy 0.868 (59/68).**
   - That is 0.045 below its dev estimate (0.935), but inside the test CI.
   - The CI is wide (±0.07), as the plan expected for 68 clips.
2. **The skeleton arms rank on test roughly as on dev, with no significant difference between them under (d).**
   - CTR-GCN is level with EfficientGCN.
   - The original setup is level: +0.017, CI includes 0.
   - ST-GCN is lower: −0.077 under (d), and significantly lower under (a).
   - All four skeleton arms lose 0.02–0.08 from dev to test. Most of the loss is the curl → pushdown
     confusion on side and oblique views.
3. **V-JEPA 2 classified all 68 test clips correctly**, for both seeds and both options, and is significantly
   better than EfficientGCN (d): +0.110 [+0.050, +0.200]. This must be read with the Stage 8 caveats:
   - The video model sees the whole frame, including equipment (barbell vs cable/rope bar), the gym and the
     camera set-up. The skeleton models see joint positions only.
   - The curl/pushdown pair that the skeleton models confuse looks similar in arm motion but different in
     equipment. That is exactly where whole-frame cues help.
   - The 68 test clips come from the same original source dataset as the 291 dev clips; only the subjects
     differ. Scene and equipment cues seen in training are therefore likely to recur in test.
   - On the out-of-domain YouTube dev clips, V-JEPA 2 was weaker than EfficientGCN (0.838 vs 0.973
     accuracy, Stage 8).
   - So **1.000 here should not be read as better generalisation to new users and places**. It shows that
     this test set rewards scene and equipment cues.
   - The sample is small: 68 clips, and the CI of the difference is wide.
4. **The decision is unchanged:** EfficientGCN (d) stays the adopted model, as fixed before the run.
   - The V-JEPA 2 result is a finding for the paper: whole-frame video features remove the curl/pushdown
     confusion on in-domain data.
   - Its cost and domain-shift caveats are in Stage 8.

## Limits

- **Small test set:** 68 clips from 25 subjects, so each class has 4–12 clips and per-class F1 is noisy.
- **Single use:** the test set is now spent. Any further model choice must come from dev data or new data.
- **Not independent of the background-cue question:** this test cannot separate equipment cues from motion
  cues for V-JEPA 2. A held-out set filmed in new places would be needed.

## Files

- **Results:** `summary.csv` / `summary.json`, `per_class_f1.csv`, `confusion_<arm>_{a,d}.csv`,
  `predictions_clips.csv` (each clip with true label, prediction and camera view)
  [not included in this repository: only the aggregate files and `errors_d.csv` are published], `camera_view_d.csv`,
  `error_overlap_d.csv`, `errors_d.csv`.
- **Checks and access:** `dev_checks.json` (the `--check` run), `dev_checks_run.json` (the checks inside
  the test run), `test_access_log.md`, `TEST_PLAN.md`.
- **Not in git:** `test_logits_<arm>.npz` hold the raw test logits. They are ignored by `results/**/*.npz`,
  stay on disk, and their SHA-256 is in `test_access_log.md`.
- **Working files:** the test inputs and features are in `workdir/research/s9_test/run_20261122_165921/`,
  not committed.
- **Code:** `scripts/eval_test_final.py`, at commit 0dc0fd9.
