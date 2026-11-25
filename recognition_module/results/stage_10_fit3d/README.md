# Stage 10: Fit3D as an out-of-domain test of the 5 frozen final models

Run on 2026-11-23. The plan was fixed beforehand, including the class mapping; see [PLAN.md](PLAN.md) and its addendum.

**Setup**
- **Models:** the five frozen final models from Stage 9 (`results/final_*`), with checkpoint SHA-256 re-verified. Nothing
  was retrained or tuned on Fit3D.
- **Options:** (a) is each seed on its own; (d) is the 2-seed ensemble plus mirror or flip. Both are as in Stages 7–9.
- **Test set:** the Stage 9 test set (hash 9c5a1976) is spent and plays no part here. Its hash was checked at the start
  and the end.

**Data:** Fit3D (Fieraru et al., *AIFit: Automatic 3D Human-Interpretable Feedback Models for Fitness Training*, CVPR
2021).
- Fit3D is licensed for **non-commercial research only**.
- No Fit3D video, frame, skeleton, feature, logit or per-clip prediction is in git. They stay under the git-excluded
  `workdir/research/s10_fit3d/`.
- This folder holds aggregate metrics only.

> **View caveat: Fit3D has no true side view.** All four Fit3D cameras are front or back views about 20–30° off-axis.
> The 3 extra subjects have one back-oblique camera each. So this stage says nothing about pure side views, the view that
> was weakest on our Stage 9 test (side-view accuracy 0.762).

## Clips and mapping

**Mapping** (fixed before any prediction):

| Fit3D exercise | Our class |
|---|---|
| squat | squat |
| deadlift | deadlift |
| pushup | push_up |
| diamond_pushup | push_up |
| side_lateral_raise | lateral_raise |
| dumbbell_biceps_curls | barbell_biceps_curl |

- Fit3D has no **chest_fly_machine, leg_raises, pull_up, tricep_dips or tricep_pushdown** clips. A prediction of any of
  these is an error.
- Every model predicts over all 10 classes, with nothing masked.

**Sets:**
- **Main, 192 clips:** 8 subjects × 4 cameras × 6 exercises, trimmed to the annotated rep span (`rep_ann.json`, 5 reps).
- **Extra, 18 clips:** 3 subjects × 1 camera × 6 exercises, using the whole video because there are no rep annotations.
- **All:** the 210 clips together.

**Inputs:**
- **Skeleton arms:** MediaPipe v2 on every frame at 50 fps, 135,513 frames.
  - A pose was detected in 96.2% of frames and none were skipped.
  - The extractor check passed: 2 dev clips re-extracted gave identical JSON.
  - The dev rebuild checks from Stage 9 all reproduced their dev numbers ([checks.json](checks.json)).
- **V-JEPA 2:** the Stage 9 eval path on the trimmed span of each mp4.

**No prediction: 3 clips** (PLAN.md addendum, fixed before any prediction was saved).
- The clips are pushup s09 camera 50591643, and diamond_pushup s11 cameras 60457274 and 65906101, all back or oblique
  push-ups.
- A valid pose is present in only 19–25% of their frames, so no 60-frame window reaches the training rule of at least 50%
  present.
- The three window arms (EfficientGCN, CTR-GCN, ST-GCN) therefore give `no_prediction`, which is **scored as an error**.
- The original and V-JEPA 2 arms take the whole clip and always predict.
- The `all_predicted` line (207 clips) is a reference only.

## Results

### Scoring

- **Bootstrap CI:** 95%, clustered by subject, 2,000 resamples, seed 0. Clip-level CIs are in `summary.csv` for reference.
- **Accuracy is the clearer number here.** Macro-F1 is over the 5 mapped classes only. A clip predicted as a class Fit3D
  does not contain lowers recall but no mapped class's precision, so macro-F1 sits well above accuracy (0.92 vs 0.81).
- The dev and Stage 9 columns are 10-class macro-F1, so they compare only roughly.

### All 210 clips, option (d)

| Arm | Acc | Macro-F1 [subject CI] | Absent-class % | No pred % | vs EffGCN (d), macro-F1 [CI] | Dev (d) | Stage 9 test (d) |
|---|---|---|---|---|---|---|---|
| **EfficientGCN** | 0.814 | 0.920 [0.903, 0.935] | 16.7 | 1.4 | — | 0.935 | 0.891 |
| CTR-GCN | 0.810 | 0.917 [0.896, 0.931] | 17.1 | 1.4 | −0.002 [−0.022, +0.010] | 0.933 | 0.878 |
| ST-GCN | 0.781 | 0.886 [0.852, 0.916] | 17.6 | 1.4 | −0.034 [−0.065, −0.007] | 0.893 | 0.813 |
| Original setup | **0.857** | 0.923 [0.900, 0.944] | 12.9 | 0 | +0.004 [−0.017, +0.032] | 0.924 | 0.908 |
| V-JEPA 2 | 0.800 | 0.893 [0.864, 0.916] | 16.7 | 0 | −0.026 [−0.050, −0.001] | 0.941 | 1.000 |

### Each set, macro-F1 (accuracy)

| Arm | Main 192, (a) | Main 192, (d) | Extra 18, (d) | All_predicted 207, (d) |
|---|---|---|---|---|
| EfficientGCN | 0.919 (0.815) | 0.921 (0.818) | 0.900 (0.778) | 0.923 (0.826) |
| CTR-GCN | 0.926 (0.820) | 0.925 (0.818) | 0.829 (0.722) | 0.921 (0.821) |
| ST-GCN | 0.877 (0.771) | 0.884 (0.781) | 0.900 (0.778) | 0.889 (0.792) |
| Original setup | 0.911 (0.846) | 0.923 (0.865) | 0.900 (0.778) | 0.936 (0.870) |
| V-JEPA 2 | 0.873 (0.789) | 0.898 (0.807) | 0.831 (0.722) | 0.892 (0.802) |

- The extra set has only 3 subjects, so its CIs are very wide (see `summary.csv`).
- Its paired differences are mostly exactly 0, because the bootstrap resamples only 3 subjects.

### Per class, F1 (d), all 210 clips

| Arm | Curl | Deadlift | Lateral raise | Push-up | Squat |
|---|---|---|---|---|---|
| EfficientGCN | 1.000 | 0.986 | 0.986 | 0.641 | 0.986 |
| CTR-GCN | 1.000 | 0.986 | 1.000 | 0.600 | 1.000 |
| ST-GCN | 1.000 | 1.000 | 0.906 | 0.600 | 0.921 |
| Original setup | 0.959 | 0.814 | 1.000 | 0.843 | 1.000 |
| V-JEPA 2 | 0.923 | 0.971 | 0.933 | 0.667 | 0.972 |

## Breakdowns (option (d), all 210 clips)

### Accuracy by view ([by_view.csv](by_view.csv))

| Arm | Front-oblique (96) | Back-oblique (96) | Back single camera (18) |
|---|---|---|---|
| EfficientGCN | 0.969 | 0.667 | 0.778 |
| CTR-GCN | 0.969 | 0.667 | 0.722 |
| ST-GCN | 0.896 | 0.667 | 0.778 |
| Original setup | 0.979 | 0.750 | 0.778 |
| V-JEPA 2 | 1.000 | 0.615 | 0.722 |

### Accuracy by exercise and view

| Exercise / view | EffGCN | CTR-GCN | ST-GCN | Original | V-JEPA 2 |
|---|---|---|---|---|---|
| pushup, front-oblique | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 |
| pushup, back-oblique | **0.00** | **0.00** | **0.00** | 0.69 | **0.00** |
| diamond_pushup, front-oblique | 0.88 | 0.81 | 0.81 | 0.88 | 1.00 |
| diamond_pushup, back-oblique | 0.06 | **0.00** | **0.00** | 0.50 | 0.06 |
| deadlift, back-oblique | 0.94 | 1.00 | 1.00 | **0.31** | 0.94 |
| curl, back-oblique | 1.00 | 1.00 | 1.00 | 1.00 | 0.69 |
| lateral raise, front-oblique | 0.94 | 1.00 | 0.62 | 1.00 | 1.00 |
| squat, all views | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

The tables by exercise and by subject are in [by_exercise_d.csv](by_exercise_d.csv) and
[by_subject_d.csv](by_subject_d.csv).

## Findings

1. **From front-oblique views the problem is nearly solved for every arm.** Accuracy is 0.90–1.00, and EfficientGCN (d)
   reaches 0.969.
   - The mapped classes transfer to a new dataset, new people, a new studio and a new camera height without retraining.
2. **Push-ups filmed from behind are the main failure.** All skeleton window arms and V-JEPA 2 predict **tricep_dips**
   for them, a class Fit3D does not contain.
   - EfficientGCN (d) sends 34 of 70 push-up clips to tricep_dips, and 3 more get no prediction.
   - Seen from behind and above, the body is foreshortened and the arms bend beside the torso, which looks like a dip.
   - Our training data has few or no push-ups filmed from behind. This is a **view-coverage gap in the training data**,
     not a Fit3D artefact.
   - This one confusion accounts for almost all of the 13–18% absent-class rate.
3. **The original setup is the most view-robust on push-ups** (back-oblique push-ups 0.69 vs 0.00), probably because it
   uses whole-clip, shoulder-relative coordinates.
   - It pays for this on deadlifts: 11 of 35 go to tricep_dips, and back-oblique deadlift accuracy is 0.31.
   - Its overall accuracy is highest (0.857), but its macro-F1 is level with EfficientGCN (+0.004 [−0.017, +0.032]).
4. **EfficientGCN (d) and CTR-GCN are level again**, as on dev and in Stage 9. **ST-GCN is worse again**, now with a CI
   that excludes 0 (−0.034 [−0.065, −0.007]).
5. **The result for V-JEPA 2 flips on out-of-domain data.**
   - It was 1.000 on the Stage 9 test, which comes from the same source dataset as dev.
   - On Fit3D it is the **weakest arm under (a)** (−0.055 [−0.089, −0.032]) and below EfficientGCN under (d) (−0.026
     [−0.050, −0.001]).
   - It also makes errors no skeleton arm makes: curl → lateral raise (5/35) and deadlift → squat.
   - This supports the Stage 9 caveat that its test score drew on scene and equipment cues that do not transfer. Keeping
     EfficientGCN (d) as the adopted model is consistent with this.
6. **Untrimmed whole videos (extra set) cost about 0.04 accuracy** for EfficientGCN (main 0.818 → extra 0.778). The
   sample is small: 18 clips from 3 subjects.

## Caveats

- **Not a test set.** Fit3D is out-of-domain evaluation data, and the Stage 9 test remains the headline number.
- **Results-driven work.** Any model change motivated by these results (for example adding back-view push-ups) would make
  Fit3D a development set for that change.
- **Few independent units.** There are only 11 subjects, and the 4 cameras of a subject film the same performance. This
  is why the CIs are subject-clustered.
- **No side view, and only 5 of our 10 classes.** Errors involving the other 5 classes can only be false positives.
- **The 3 unpredicted clips** come from the pose-presence rule. A deployed app would also give no output there.
- **The plan's step 5 time estimate was conservative.** MediaPipe ran at about 27 fps with 6 workers (1.4 h) rather than
  13.6 fps.

## Files

- [PLAN.md](PLAN.md): the plan and mapping, plus the 2026-11-23 addendum on clips with no valid window.
- [checks.json](checks.json): the pre-checks, the dev rebuild checks and the extractor check.
- [summary.csv](summary.csv) and [summary.json](summary.json): per set, arm and option.
  - Accuracy and macro-F1 (per seed under (a)), with subject and clip CIs.
  - The absent-class and no-prediction rates.
  - The paired differences against EfficientGCN (d) and EfficientGCN under the same option.
- [per_class_f1.csv](per_class_f1.csv) and [absent_class_predictions.csv](absent_class_predictions.csv): per true class.
- `confusion_{main,all}_{arm}_{a,d}.csv`: 5 true × (10 + no_prediction) predicted, counts summed over seeds under (a).
- [by_view.csv](by_view.csv), [by_exercise_d.csv](by_exercise_d.csv) and [by_subject_d.csv](by_subject_d.csv).
- Code: `scripts/eval_fit3d.py`, `src/research/vjepa2/data.py` (the `span` source) and `tests/test_eval_fit3d.py`.
