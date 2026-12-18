# CoachVision: results briefing for the mid-defence PPT

Written for: you, as a speaker's reference to build slides from. Every number is copied from the repo's result files
(sources in brackets, paths relative to `recognition_module/`). Where something was **not** measured, it says so; please keep
those caveats on the slides, they are what protects you in Q&A.

---

## 0. The 60-second story

1. **Task:** recognise which of 10 gym exercises a person is doing from a phone camera, count reps, and give form feedback.
2. **Approach:** MediaPipe pose -> skeleton -> small graph network (EfficientGCN-B0, 0.30 M parameters) -> label every 0.5 s.
3. **We did not trust the first number.** The inherited baseline (0.885) was inflated by data leakage. We rebuilt the evaluation
   (split by person, last epoch, fixed rules written before each run) and got an honest dev score of **0.935 macro-F1**.
4. **We compared 5 models** on identical clips and folds: EfficientGCN (ours), the original setup, CTR-GCN, ST-GCN, V-JEPA 2 (video).
5. **One test run, opened once:** **0.891 macro-F1, 0.868 accuracy** (68 clips). **Out-of-domain (Fit3D):** 0.814 accuracy,
   0.969 from front-oblique views.
6. **Newer final model B1** (more data): **0.982 macro-F1** on a new held-out set of 113 clips (not comparable to 0.891).
7. **Rep counting (R3b):** 0.97 reps average error on dev; **failed** its one Fit3D test (1.23). Reported honestly.
8. **Form feedback** (curl, squat, push-up): rule-based, working in the demo, thresholds provisional, not coach-validated.

---

## 1. Project pipeline (for an architecture slide)

| Stage | What | Module |
|---|---|---|
| Pose | MediaPipe Pose Landmarker heavy, 19 body joints (world coordinates) | recognition |
| Recognition | EfficientGCN-B0, 2-second windows (60 frames @ 30 fps), 2 seeds, mirror averaging ("option d") | recognition |
| Rep counting | R3b: repeating pattern in model features + joint-angle fallback for short clips | rep_count |
| Form feedback | Rule engine on joint angles (BC/SQ/PU checks), per-rep grading, HTML report | `src/form_rules/` |
| Demo | FastAPI + browser UI, CPU live pipeline | `demo_app/` |

**10 classes:** barbell biceps curl, chest fly machine, deadlift, lateral raise, leg raises, pull-up, push-up, squat,
tricep dips, tricep pushdown (picked from 22 Kaggle classes by data quality only).

---

## 2. Data

| Source | Use | Clips |
|---|---|---|
| Kaggle "Workout/Exercises Video" (CC BY-NC-SA 4.0) | dev + held-out test | 291 dev + 68 test (our 10 classes) |
| YouTube clips | extra training ("A2") | 37 |
| Instagram clips | rejected experiment ("A3") | 45 |
| B1 additions (Instagram 143, CFRep 24, Kaggle search 8, YouTube 1) | final B1 training | 176 |
| Fit3D (CVPR 2021, non-commercial) | out-of-domain evaluation only, never trained on | 210 clips, 11 subjects |

- **A2 dev pool:** 328 clips (291 + 37), 129 distinct people. **Test:** 68 clips, 25 people, none in dev.
- **B1 training:** 504 clips (328 + 176). B1 test: separate 113-clip set.
- Camera views of the 291 Kaggle dev clips: front/back 171, side 72, oblique 48.
- Splits are **by person** (StratifiedGroupKFold, 5 folds), so no person is in both train and validation.
- Skeleton extraction v2 (heavy model, 2 poses/frame) cut missing frames from **8.7% to 5.5%**.

Per-class dev clip counts: curl 53, chest fly 23, deadlift 27, lateral raise 35, leg raises 20, pull-up 24, push-up 49, squat 29,
dips 21, pushdown 47. Test: curl 11, chest fly 6, deadlift 5, lateral raise 5, leg raises 4, pull-up 6, push-up 12, squat 5,
dips 4, pushdown 10. [`docs/DATA_CARD.md`]

---

## 3. Recognition: how the model improved (research pipeline)

Each experiment changed one thing, with the pass/fail rule written before it ran. Macro-F1 is pooled over validation folds at the
**last epoch** (never a best epoch picked on validation). [`research_record/SUMMARY_research_pipeline.md`, `RESULTS_LEDGER.md`]

### 3.1 Starting point (inherited baseline)
- EfficientGCN-B0, 22 classes, video-level 80/20 split: top-1 **0.887**, macro-F1 **0.885** [0.800, 0.934].
- **An upper bound, not an honest score:** same person can be in train and eval; checkpoint chosen on the eval set (epoch 67);
  single seed; 21 clips silently dropped; zero-filled missing frames.

### 3.2 Experiment ladder

| Stage | Change | Macro-F1 [95% CI] | Verdict |
|---|---|---|---|
| 0b | Skeletons v2 (heavy model, 2 poses) | missing frames 8.7% -> 5.5% | adopted |
| 1 | Automatic person IDs, 10 classes, person-wise split, test set locked | no model run | adopted |
| 2 | **Honest baseline**: 10 classes, person-wise 5-fold, 19 joints, 30 fps, 2-s windows, 70 epochs | **0.919** [0.858, 0.950] | new base |
| 2 | A1: 35 epochs instead of 70 | 0.906 [0.832, 0.943] | not worse, half the GPU time -> base |
| 3 | Quality gate / person tracking (blind check) | gate recall 0.08, no gain | gate off |
| 4 | **A2**: + 37 YouTube clips | 0.913 [0.836, 0.953]; 5-fold mean 0.904 vs 0.884 | **adopted** |
| 4 | Balanced class sampler | no gain | dropped |
| 5 | Rotation augmentation +-15 deg | +0.008 (fold SD 0.040) | not a clear gain |
| 5 | Joint noise + joint dropout | -0.017 (curl -0.055) | rejected |
| 4/6 | A3: + 45 Instagram clips | 0.912 vs A2 0.916; deadlift -0.060 | rejected, keep A2 |
| 6 | Fix 1: quality gate on A3 | 0.905 | rejected |
| 6 | Fix 2: cap 40 windows per person | 0.913, deadlift false positives 4.07% | rejected |
| 6 | Fix 3: class-weighted loss | 0.915, deadlift false positives 3.03% | rejected |
| 6 | Second pose pass on person crop | jitter -12% (30% needed) | stopped |
| 6 | Visibility-aware input (hide low-visibility legs) | 0.903 / 0.904 | rejected |
| 6 | **Prediction-time option (d)**: every-frame windows + mirror averaging + 2-seed ensemble (no retraining) | **0.935** [0.905, 0.959], **+0.019** [+0.008, +0.033] | **adopted** |

Prediction options on dev (A2, same 328 clips): current 0.916 -> every window 0.922 -> + mirror 0.923 -> **+ 2-seed ensemble 0.935**.
Rule to adopt: macro-F1 >= 0.9257, no class drop > 0.05, deadlift false positives <= 2%. Only (d) passed.

**Talking points**
- Many ideas (augmentation, extra data, loss weighting, input masking) did **not** help; we kept only what passed a pre-written rule.
- The only measured gain on the same clips is option (d), **+0.019**.
- **No honest 10-class number exists for the original setup before our re-run**, so 0.885 (22 classes, leaky) cannot be put next to 0.935.
  The like-for-like re-run of the original setup on our data gives **0.924** (d).

### 3.3 Final A2 model on dev (5-fold CV, 328 clips, option d)
- Macro-F1 **0.935** [0.905, 0.959], accuracy **0.936**, 21 wrong clips out of 328.
- Deadlift false positives: 1.45% of non-deadlift windows, 0.33% of non-deadlift clips; 91.1% of deadlift windows recognised.

| Class | Dev F1 |
|---|---|
| push-up | 0.980 |
| deadlift | 0.963 |
| leg raises | 0.950 |
| squat | 0.947 |
| tricep pushdown | 0.936 |
| chest fly | 0.933 |
| pull-up | 0.920 |
| barbell curl | 0.913 |
| tricep dips | 0.905 |
| lateral raise | 0.904 |

---

## 4. Model comparison (5 models, identical clips and folds)

All trained on the same 328 dev clips, same 5 person-grouped folds, same scoring code, each with its authors' published recipe
(no tuning on our folds). [`reports/COMPARISON.md`]

| Model | Input | Params | Dev macro-F1 | Test macro-F1 | Test acc | Fit3D acc | GPU ms/clip (d) |
|---|---|---|---|---|---|---|---|
| **EfficientGCN-B0 A2 (shipped)** | skeleton | **0.30 M** | 0.935 [0.905, 0.959] | 0.891 [0.800, 0.950] | 0.868 | 0.814 | 174 |
| EfficientGCN original setup | skeleton (whole clip, 33 joints) | 0.35 M | 0.924 [0.888, 0.952] | 0.908 [0.834, 0.958] | 0.882 | **0.857** | 29 |
| CTR-GCN | skeleton | 1.43 M | 0.933 [0.902, 0.958] | 0.878 [0.779, 0.944] | 0.868 | 0.810 | 520 |
| ST-GCN | skeleton | 3.08 M | 0.893 [0.856, 0.926] | 0.813 [0.712, 0.889] | 0.809 | 0.781 | 239 |
| V-JEPA 2 + probe | RGB video | 353 M (49 M trained) | **0.941** [0.911, 0.964] | 1.000 [1.000, 1.000] | 1.000 | 0.800 | 2,029 |

Test = 68 clips, Fit3D = 210 clips, dev = 328 clips. GPU = RTX 3080 Laptop.

### 4.1 Which differences are real (paired bootstrap vs EfficientGCN A2; CI containing 0 = tie)

| Model | Dev | Test | Fit3D macro-F1 |
|---|---|---|---|
| Original setup | -0.011 tie | +0.017 tie | +0.004 tie |
| CTR-GCN | -0.002 tie | -0.013 tie | -0.002 tie |
| ST-GCN | **-0.042 worse** [-0.077, -0.008] | -0.077 tie (worse under option a) | **-0.034 worse** [-0.065, -0.007] |
| V-JEPA 2 | +0.006 tie | **+0.110 better** [+0.050, +0.200] | **-0.026 worse** [-0.050, -0.001] |

### 4.2 Dev detail (Stage 7/8): options (a) and (d)

| Model | (a) macro-F1 | (d) macro-F1 | GFLOPs/input | Deadlift FP clips (d) |
|---|---|---|---|---|
| EfficientGCN | 0.916 | 0.935 | 0.24 | 0.33% |
| CTR-GCN | 0.928 | 0.933 | 0.67 | 1.00% |
| ST-GCN | 0.869 | 0.893 | 1.29 | 1.00% |
| Original | 0.901 | 0.924 | 1.18 | 0.33% |
| V-JEPA 2 | 0.942 | 0.941 | 5,766 (a) / 13,130 (d) per clip | 0.66% |

### 4.3 Per-class F1 (option d)

| Class | A2 dev | A2 test | A2 Fit3D | Orig test | CTR test | ST test | V-JEPA test |
|---|---|---|---|---|---|---|---|
| barbell curl | 0.913 | **0.533** | 1.000 | 0.533 | 0.706 | 0.308 | 1.000 |
| chest fly | 0.933 | 0.833 | - | 1.000 | 0.800 | 0.667 | 1.000 |
| deadlift | 0.963 | 1.000 | 0.986 | 1.000 | 1.000 | 1.000 | 1.000 |
| lateral raise | 0.904 | 0.909 | 0.986 | 1.000 | 0.833 | 0.769 | 1.000 |
| leg raises | 0.950 | 1.000 | - | 1.000 | 1.000 | 0.889 | 1.000 |
| pull-up | 0.920 | 1.000 | - | 0.923 | 1.000 | 0.909 | 1.000 |
| push-up | 0.980 | 1.000 | **0.641** | 0.960 | 1.000 | 0.960 | 1.000 |
| squat | 0.947 | 0.889 | 0.986 | 0.889 | 0.889 | 1.000 | 1.000 |
| tricep dips | 0.905 | 1.000 | - | 1.000 | 0.800 | 0.889 | 1.000 |
| tricep pushdown | 0.936 | 0.741 | - | 0.769 | 0.750 | 0.741 | 1.000 |

Test per-class F1 rests on 4-12 clips per class: noisy. Fit3D has only 5 of the 10 classes.

### 4.4 Why we ship EfficientGCN-B0 A2
1. Ties the best skeleton models on dev, test and Fit3D (no skeleton model is significantly better).
2. Smallest (0.30 M params, 0.243 GFLOPs/window), works on 2-second windows, so it labels every 0.5 s live.
3. Holds up on new people and a new studio (Fit3D front-oblique 0.969).
4. Runs on a laptop CPU (about 99 ms per update, 16.3 fps whole pipeline).
5. The decision was fixed **before** the test run (`results/stage_9_test/TEST_PLAN.md`).

### 4.5 The V-JEPA 2 warning (a great slide)
V-JEPA 2 scored a perfect **1.000 on test**, but we do **not** read it as a better recognizer:
- On the 37 YouTube dev clips (new places/cameras) accuracy is **0.838 vs 0.973** for EfficientGCN.
- On Fit3D (new studio) it is **below** EfficientGCN (-0.026) and makes errors no skeleton model makes (curl -> lateral raise 5/35).
- Test clips come from the same source as dev, so a video model can use background and equipment cues, not just movement.
- It is about 1,170x larger and 12-55x slower, and needs video, not just skeletons (privacy).

**Take-away:** skeleton models transfer to new places; the video model's advantage disappears out-of-domain.

---

## 5. Final test result (Stage 9, opened exactly once, 68 clips, 25 people)

Run 2026-11-22; all 5 models evaluated in one run; no model/option/threshold changed afterwards.

| Model | Test macro-F1 (d) | Accuracy (d) | Errors (d) | Test minus dev |
|---|---|---|---|---|
| **EfficientGCN A2 (headline)** | **0.891** [0.800, 0.950] | 0.868 (59/68) | 9 | -0.045 |
| EfficientGCN original | 0.908 [0.834, 0.958] | 0.882 | 8 | -0.016 |
| CTR-GCN | 0.878 [0.779, 0.944] | 0.868 | 9 | -0.055 |
| ST-GCN | 0.813 [0.712, 0.889] | 0.809 | 13 | -0.080 |
| V-JEPA 2 | 1.000 | 1.000 | 0 | +0.059 |

Option (a) for EfficientGCN A2: macro-F1 0.882, accuracy 0.868.

**Accuracy by camera view (A2, option d):**

| View | Clips | EfficientGCN A2 | Original | CTR-GCN | ST-GCN | V-JEPA 2 |
|---|---|---|---|---|---|---|
| front / back | 22 | 0.955 | 0.955 | 0.909 | 0.955 | 1.000 |
| oblique | 25 | 0.880 | 0.920 | 0.840 | 0.720 | 1.000 |
| side | 21 | **0.762** | 0.762 | 0.857 | 0.762 | 1.000 |

**Error analysis:** 7 of 9 errors are **barbell curl -> tricep pushdown** (side/oblique views). The other 2: chest fly -> lateral
raise, squat -> chest fly. Zero deadlift false positives on test clips (0.56% of windows).

**Honest caveat:** the CI lower bound (0.800) is below the project's 0.85 macro-F1 target. 68 clips is small.

---

## 6. Out-of-domain test: Fit3D (Stage 10, 210 clips, 11 subjects, never trained on)

Frozen models, mapping fixed before any prediction. Fit3D has 5 of our 10 classes (squat, deadlift, push-up incl. diamond,
lateral raise, curl). Any prediction of the other 5 classes counts as an error. **Fit3D has no true side view** (cameras are front
or back, 20-30 deg off axis).

### 6.1 All 210 clips, option (d)

| Model | Accuracy | Macro-F1 (5 classes) [subject CI] | vs EffGCN |
|---|---|---|---|
| EfficientGCN A2 | 0.814 | 0.920 [0.903, 0.935] | - |
| Original setup | **0.857** | 0.923 [0.900, 0.944] | +0.004 tie |
| CTR-GCN | 0.810 | 0.917 [0.896, 0.931] | -0.002 tie |
| ST-GCN | 0.781 | 0.886 [0.852, 0.916] | -0.034 worse |
| V-JEPA 2 | 0.800 | 0.893 [0.864, 0.916] | -0.026 worse |

Accuracy is the clearer number: macro-F1 is over 5 classes only, so predictions of absent classes lower recall without hurting precision.

### 6.2 Per class F1 (A2): curl 1.000, deadlift 0.986, lateral raise 0.986, squat 0.986, **push-up 0.641**

### 6.3 Accuracy by view

| Model | Front-oblique (96) | Back-oblique (96) | Back, single camera (18) |
|---|---|---|---|
| EfficientGCN A2 | **0.969** | 0.667 | 0.778 |
| Original | 0.979 | 0.750 | 0.778 |
| CTR-GCN | 0.969 | 0.667 | 0.722 |
| ST-GCN | 0.896 | 0.667 | 0.778 |
| V-JEPA 2 | 1.000 | 0.615 | 0.722 |

### 6.4 Findings
1. **From front-oblique views the problem is nearly solved** (0.90-1.00 for every model): the model transfers to new people, a
   new studio, and a new camera height with no retraining.
2. **Main failure: push-ups filmed from behind.** 34 of 70 push-up clips are predicted tricep dips (3 more get no prediction). Back-oblique
   push-up accuracy is **0.00** for A2, CTR-GCN, ST-GCN and V-JEPA 2. Cause: training data has few or no back-view push-ups
   (**a view-coverage gap**, not a Fit3D artefact).
3. The original setup is most robust here (back-oblique push-up 0.69) but fails on deadlifts (11/35 -> dips, back-oblique 0.31).
4. EfficientGCN and CTR-GCN level again; ST-GCN worse again.
5. **V-JEPA 2 flips:** perfect on test, weakest under option (a) on Fit3D -> supports the scene-cue explanation.
6. Untrimmed whole videos cost about 0.04 accuracy (0.818 -> 0.778; only 18 clips).
7. 3 clips (back/oblique push-ups, pose in only 19-25% of frames) get no prediction and are scored as errors.

**Caveat for the panel:** Fit3D is out-of-domain evaluation, not a test set; the Stage 9 test remains the headline number.

---

## 7. Final model B1 (default since recognition-v1.1)

- Same architecture and prediction rule as A2, trained on **504 clips** (328 + 176 new), 6,567 windows/epoch, 35 epochs, 2 seeds.
- Frozen 2026-12-12, then tested **once** on a new held-out set (113 clips): macro-F1 **0.982** [0.946, 1.000], accuracy **0.982**
  [0.952, 1.000] (111 of 113 correct).
- Per-class counts: 5-16 clips; squat and deadlift come from only 3 people in one gym.
- **Not comparable to A2's 0.891** (different test set), and the set is now spent.
- B1 made no curl/pushdown errors on its test set, but that set has only 5 side-view curls. Limits 3, 4, 7, 8, 11 were not re-measured for B1.
- **Licence:** B1 uses 24 CFRep clips whose licence is unconfirmed, so the **B1 weights stay private**.

---

## 8. Speed and deployment (Stage 12, i9-11900H CPU)

| Measure | Result |
|---|---|
| MediaPipe heavy per frame | 85.6 ms (11.5 fps, 1 worker); 15.9 fps with 2 workers |
| Pre-processing per 0.5-s update | 14.8 ms |
| Model per update, option (d) (4 forward passes) | 83.9 ms CPU, 71.1 ms GPU |
| **Whole live pipeline** | **16.3 fps** (per video 14.8-21.5); target >= 15 fps: **borderline** |
| Update while pose runs | 160 ms median; frame-to-label about 285 ms vs 300 ms budget |
| Offline whole 31.5-s video | 140 s (4.5 s per video second) |

Live-vs-offline parity: logit difference <= 1.9e-6 on tested dev clips.

---

## 9. Rep counting (R3b)

**Method:** detect repeating pattern in the recognition model's features; if it finds 0 or 1 rep, fall back to a joint-angle
peak count. Frozen 2026-12-14. Rules were written and committed before the code.

| Metric | Result |
|---|---|
| Dev MAE (245 sets) | 1.08 (R3) -> **0.97** [0.78, 1.20] with R3b (limit 1.0) |
| Exact count | 0.38 -> 0.44 |
| Within +-1 rep | 0.82 -> 0.84 |
| Bias | -0.22 -> -0.07 |
| Fallback effect | 25 sets triggered: 21 better, 4 same, **0 worse** (total error 49 -> 21) |

**Per-class MAE (R3 -> R3b):** curl 1.40 -> 1.40; chest fly 0.81 -> 0.77; deadlift 0.76 -> 0.55; lateral raise 0.83 -> 0.67;
leg raises 1.35 -> 1.18; pull-up 1.17 -> 1.00; push-up 2.00 -> 1.44; squat 0.88 -> 0.65; dips 1.00 -> 1.00; pushdown 0.67 -> 0.54.

**Honest limits**
- The dev MAE is **optimistic**: tuned on those sets, and B1 was trained on those clips.
- **One-time Fit3D rep test: FAIL.** MAE **1.23** [0.92, 1.54] on 96 full videos of 4 new people (limit 1.0); it over-counts by about one rep.
  Always answering "5" would score 0.04, because Fit3D has almost only 5-rep sets, so Fit3D cannot validate counting on its own.
- **False reps when the person stands still or walks** (a 72-s standing-still trace gave 29 reps).
- Per-class prominence tuning had no effect; the whole gain came from the fallback.

**Two fixes tried and rejected under their own pre-written rules:**

| Fix | Overall MAE | Classes worse | Verdict |
|---|---|---|---|
| Movement guard (rep needs a 20-deg joint swing) | 0.97 -> 1.10 | 7 of 10 | FAIL (removed 75 of 1,613 reps) |
| 5-second movement gate | 0.97 -> 0.959 | 4 of 10 (each by 1 rep total) | FAIL on per-class criterion; demo-only flag `COACH_REPS_GATE=1` |

Live traces (counted offline, descriptive only): standing still 72 s: R3b **29** -> guard 1 / gate 1; 16 curls then standing: 19 -> 16 / 17;
lateral raise (right side): 16 -> 16 / 16. The 20-deg threshold was chosen after seeing these traces, so they are a description, not evidence.

---

## 10. Form feedback (curl, squat, push-up), the newest module

Rule-based on joint angles from the skeleton (`src/form_rules/`). Each rep is graded from derived numbers only (no video or
landmarks stored in the report).

**Rep categories:** *valid full* (full range, all assessable checks pass), *form-failed* (full range but a check fails), *partial*
(range not reached), *unverified* (no rep boundaries, e.g. fallback-only counts). Checks that cannot be seen from the camera view
are "not assessable" and skipped. Recounts replace records, so nothing is double-counted. End screen: downloadable HTML report with
summary cards, elbow-angle and trunk-sway charts against thresholds, per-rep table.

| Check | Cue | Fails when | Views |
|---|---|---|---|
| BC1 | Keep elbows by your sides | upper arm to trunk (90th pct) > 45 deg | side, front-oblique |
| BC2 | Don't swing your body | trunk lean range > 15 deg (front: > 22 deg equivalent) | side, front-oblique |
| BC3 | Curl all the way up | min elbow angle > 131 deg | side, front-oblique |
| BC4 | Lower the bar further | max elbow angle < 140 deg | side, front-oblique |
| SQ1 | Go a bit lower | knee angle at bottom > 100 deg | any |
| SQ2 | Push your knees out | knee/ankle distance < 0.8 | front |
| SQ3 | Keep your chest up | trunk lean at bottom > 37.3 deg | side |
| SQ4 | Sit back | knee ahead of toe > 0.35 shin length | side, diagonal |
| SQ5 | Feet shoulder width | foot/shoulder ratio outside 0.9-2.8 | front, diagonal |
| PU1 | Keep body straight | shoulder-hip-ankle (10th pct) < 150 deg | side |
| PU2 | Lower chest more | min elbow angle > 110 deg | side, diagonal |
| PU3 | Tuck elbows in | upper arm to torso at bottom > 70 deg | any |

Thresholds adjusted after first runs: BC1 36.9 -> 45, BC2 22.1 -> 15, BC4 149.4 -> 140, SQ5 low 1.2 -> 0.9, SQ4 0.05 -> 0.35, PU1 159.4 -> 150.

**Validation status (be upfront):** unit and integration tests exist (`tests/test_form_rules.py`, `tests/test_curl_set.py`, 19 test
functions covering views, multiple simultaneous failures, not-assessable cases, valid/partial/form-failed/unverified reps, recounts).
**There is no accuracy number for form feedback** (no coach-labelled reps). All thresholds are **provisional, not coach-certified**.
Present it as a working prototype with an evaluation script (`scripts/s17_form_eval.py`), not a validated result.

---

## 11. Known limitations (for the Q&A slide)

1. Only 10 exercises; no "other" class, so standing still or walking is often labelled biceps curl.
2. Side-view curl vs tricep pushdown (test side accuracy 0.762).
3. Push-ups filmed from behind fail (Fit3D back-oblique 0.667).
4. No output when the body is barely visible (`no_body`).
5. Small test sets (68 and 113 clips), wide confidence intervals; A2 test CI lower bound 0.800 < 0.85 target.
6. Dev-to-test drop 0.935 -> 0.891, mostly the curl/pushdown confusion.
7. CPU speed borderline (16.3 fps vs 15 target).
8. Confidence (0.7) and idle (0.08) thresholds were set with an earlier model and not re-checked.
9. One person only (MediaPipe pose index 0).
10. Rep counter fails its Fit3D test and counts false reps when idle.
11. Licences are non-commercial (CC BY-NC-SA 4.0); B1 weights private (CFRep licence unconfirmed).
12. MediaPipe tries to send anonymous telemetry to Google (privacy check pending).

---

## 12. Suggested slide outline

1. Problem and system pipeline (section 1)
2. Data and honest splits (section 2)
3. Why the baseline was inflated, and how we fixed the evaluation (3.1)
4. Experiment ladder: what helped vs what did not (3.2)
5. Five-model comparison table (4) plus the "real vs noise" paired table (4.1)
6. Per-class results and confusion (4.3, 5)
7. Test result, view breakdown, error analysis (5)
8. Fit3D out-of-domain results (6)
9. V-JEPA 2: why the perfect score is misleading (4.5)
10. B1 final model (7)
11. Speed and live demo (8)
12. Rep counting results and failure (9)
13. Form feedback design (10)
14. Limitations and future work (11)

**Figures ready to drop in** (`recognition_module/reports/figures/`): `fig_comparison.png`, `fig_accuracy_by_view.png`,
`fig_params_vs_score.png`, `fig_confusion_final_a2_test.png`, `fig_confusion_final_a2_fit3d.png`.
Tables also as CSV/MD: `table_comparison`, `table_per_class_f1`, `table_accuracy_by_view`.

---

## 13. Likely defence questions

- **Why 0.935 on dev but 0.891 on test?** Test is 68 clips (CI [0.800, 0.950]), and 7 of 9 errors are side-view curl vs pushdown; dev
  to test drop is within the CI. We never tuned on test.
- **Why not V-JEPA 2 if it got 1.000?** Same-source test, scene cues; 0.838 on YouTube clips and below us on Fit3D; 1,170x bigger.
- **Why not CTR-GCN?** Statistically tied, 4.7x the parameters, 3x slower, higher deadlift false positives.
- **Is 0.935 comparable to the original 0.885?** No: the original was 22 classes with leakage and a checkpoint picked on eval. The
  fair re-run of the original setup on our data is 0.924.
- **Why did so many experiments fail?** Each had a pre-registered rule; we report negatives rather than hide them.
- **Does it work in new settings?** Yes from front-oblique views (Fit3D 0.969); not from behind or reliably from the side.
- **Is form feedback validated?** Not against coach labels; thresholds are provisional and it is tested for logic only.
- **Is rep counting reliable?** 0.97 average error on tuning data; failed its independent Fit3D check (1.23). Counting is the weakest module.
