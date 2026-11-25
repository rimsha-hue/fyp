# Stage 0b: skeletons v2 (re-extraction) vs v1

**Setting (approved 2026-10-19):** MediaPipe `pose_landmarker_heavy`, `RunningMode.IMAGE`, all confidences 0.5,
`num_poses=2`. pose[0] is the primary pose; the second pose and its bounding box are stored in `other_poses`.
Code `ed8dc18`; every one of the 144,956 frame JSONs carries the same `extraction` block
([`validate_v2.json`](validate_v2.json)). v1 was full / IMAGE / 0.5. Evidence for the choice:
[`../detect_test/README.md`](../detect_test/README.md).

**Run:** `scripts/extract_v2_parallel.py --workers 6` (CPU; MediaPipe has no GPU path on Windows). The first launch
was interrupted when a session ended at 139,146 JSONs; all existing files were validated (0 bad, one setting) and
the identical command resumed the remaining 5,810 frames (7.1 min). Logs and manifests:
`data/processed/skeletons_v2_logs/`.

**Integrity:** 144,956 / 144,956 JSONs, 0 parse errors, 0 incomplete videos; 651 / 651 `relative.npy` in
`skeletons_rel_v2`, T == JSON count, no NaN/inf, 0 sanity flags ([`npy_check_report.json`](npy_check_report.json)).
**v1 is untouched:** file count, bytes and newest modification time of `skeletons/` and `skeletons_rel/` are
identical before and after ([`v1_fingerprint_before.json`](v1_fingerprint_before.json),
[`v1_fingerprint_after.json`](v1_fingerprint_after.json)).

## Missing frames per class (frames with no detected pose)

| class | videos | frames | v1 % | v2 % | clips > 70% v1 → v2 | clips worse |
|---|---|---|---|---|---|---|
| barbell_biceps_curl | 62 | 7,046 | 11.0 | 8.1 | 6 → 1 | 0 |
| bench_press | 61 | 5,960 | 27.4 | 16.0 | 4 → 4 | 4 |
| chest_fly_machine | 28 | 5,071 | 2.5 | 1.0 | 0 → 0 | 0 |
| deadlift | 32 | 5,127 | 2.4 | 1.2 | 0 → 0 | 0 |
| decline_bench_press | 11 | 4,476 | 46.1 | 28.3 | 3 → 2 | 0 |
| hammer_curl | 19 | 5,566 | 4.1 | 2.5 | 0 → 0 | 0 |
| hip_thrust | 18 | 6,009 | 9.9 | 7.0 | 0 → 0 | 1 |
| incline_bench_press | 33 | 7,106 | 25.7 | 13.7 | 1 → 0 | 1 |
| lat_pulldown | 51 | 6,276 | 11.9 | 6.4 | 2 → 2 | 1 |
| lateral_raise | 37 | 8,360 | 0.6 | 0.2 | 0 → 0 | 0 |
| leg_extension | 25 | 5,772 | 8.5 | 7.2 | 2 → 2 | 0 |
| leg_raises | 21 | 5,448 | 4.0 | 1.9 | 0 → 0 | 0 |
| plank | 7 | 9,887 | 0.5 | 0.2 | 0 → 0 | 0 |
| pull_up | 26 | 6,685 | 4.7 | 2.9 | 0 → 0 | 4 |
| push_up | 56 | 9,933 | 4.2 | 4.7 | 0 → 0 | 8 |
| romanian_deadlift | 14 | 6,543 | 15.7 | 13.5 | 0 → 0 | 0 |
| russian_twist | 13 | 5,494 | 4.8 | 3.9 | 0 → 0 | 1 |
| shoulder_press | 17 | 5,167 | 1.7 | 3.3 | 0 → 0 | 4 |
| squat | 29 | 8,520 | 2.6 | 0.8 | 0 → 0 | 2 |
| t_bar_row | 21 | 7,216 | 1.5 | 0.6 | 0 → 0 | 0 |
| tricep_dips | 20 | 7,379 | 6.5 | 3.0 | 0 → 0 | 1 |
| tricep_pushdown | 50 | 5,915 | 12.1 | 5.1 | 3 → 0 | 0 |
| **total** | **651** | **144,956** | **8.66** | **5.49** | **21 → 11** | **27** |

Source: [`compare_v1_v2_per_class.csv`](compare_v1_v2_per_class.csv) (from [`audit_per_video.csv`](audit_per_video.csv)
vs `../stage_0_original/audit_per_video.csv`). Videos with > 30% missing: 77 → 44.

- Missing frames fall by 37% overall (12,560 → 7,952) and roughly halve in the bench classes, lat pulldown and
  tricep pushdown. 10 clips drop below the old 70% line.
- **Worse in v2: 27 clips** ([`clips_worse_in_v2.csv`](clips_worse_in_v2.csv)). Most lose 1-4 frames. Four lose more:
  push-up_56 (+78 frames, 5.7% → 19.0%), shoulder press_4 (+48, 15.7% → 27.1%), shoulder press_1 (+38, 1.8% → 9.2%),
  push-up_54 (+38, 5.7% → 10.5%). push_up (4.2 → 4.7%) and shoulder_press (1.7 → 3.3%) are the only classes worse
  overall. The heavy model is not uniformly better; these clips should be checked visually before Stage 1.
- Multi-person frames rise 6,647 → 7,181 (+8%); the second pose is now stored, so selection can be done explicitly.
- **Fewer missing frames does not mean correct skeletons.** Overlays show wrong but confident skeletons in
  bench, lat pulldown, curl and RDL clips (close-ups, lying poses). See the quality-gate section.

## Quality gate and person selection on v2 (first version, `src/research/quality.py`)

`scripts/quality_gate_report.py` ran the gate (default `QualityConfig`, [`quality_gate/quality_config.json`](quality_gate/quality_config.json))
over all 651 clips. It rejects **5,312 of 137,004 detected frames (3.9%)**: bench 13.1%, incline 16.6%,
shoulder press 9.1%, chest fly 8.0%; most other classes 0.2-5%. Reasons: out_of_frame 2,744, spike 1,708,
bone_outlier 790, tiny 425, low_visibility 5 ([`quality_gate/quality_gate_per_class.csv`](quality_gate/quality_gate_per_class.csv),
per clip: `quality_gate_per_clip.csv`).

Visual check of the overlays (`quality_gate/gate_<class>.jpg`, `person_switch_check.jpg`; local, not committed):

- **Correct rejections:** tangled skeletons on lying bench/incline poses; a skeleton fitted to a photo inset in
  bench press_29 (not the lifter); back close-ups in barbell curl_58/59; legs-only close-ups in RDL_8/9 with a
  hallucinated upper body.
- **Wrong rejections:** `out_of_frame` removes valid upper-body frames where only the hips are below the image
  (lat pulldown_33/40, incline_31/32, curl_41/54): arms and shoulders are correct. Some `spike`/`tiny` rejections
  (bench_48, bench_60) also look plausible. The rule is too blunt for upper-body framing.
- **Person selection is unreliable in crowded gyms.** It switched away from pose[0] in 1,740 frames. In
  hammer curl_4, incline_15, squat_3 and lateral raise_6 the chosen pose is a bystander; in deadlift_28 both
  detected poses are spectators and the lifter has none. Most other switches are duplicates of the same person.
  pose[0] (v1 and v2 default) has the same weakness. leg raises_13 looks like a second split-screen clip (to confirm).

**Status:** the gate and selection are NOT yet fit for the training pipeline. Proposed fixes (not yet done):
(1) clip-level exerciser selection (link poses into tracks; keep the track with most motion and coverage);
(2) joint-level masking for out-of-frame hips/legs instead of rejecting the whole frame, with mid-shoulder as
fallback centre; (3) measure gate precision/recall on a hand-labelled random sample of accepted/rejected frames
before using it, rather than tuning thresholds by eye.

## Follow-up (2026-10-23)

- **Clips worse in v2, checked visually** (frames v1 detected but v2 lost, v1 skeleton drawn): push-up_56 (96 frames)
  and push-up_54 (52) are front-view push-up bottoms where v1's skeletons were tangled, so no real loss; shoulder
  press_4 (72) and shoulder press_1 (43) are a partial real loss (overhead arms roughly right in v1, torso wrong).
- **leg raises_13 is a split-screen clip** (two different scenes side by side), like plank_7.
- Both logged in `data/metadata/known_issues.csv`.
- **Person selection** was redesigned as clip-level exerciser tracking (`select_exerciser`, two variants), and the
  gate now masks only the lower body when the hips are off-screen (with mid-shoulder fallback centre). With pose[0]
  and the new gate, rejected frames drop from 5,312 to 3,040. Both are evaluated by blind labels in
  [`../stage_3_gate_check/`](../stage_3_gate_check/README.md) before any use in training.

## Known issues carried forward

- plank_7: split-screen (same person twice); 69% of plank frames; crop/exclude decided in Stage 1
  (`data/metadata/known_issues.csv`).
- dbp_4 unreadable (no skeleton); bench press_12 truncated (27 of 150 frames).
- 11 clips still > 70% missing (most are close-ups with no full body in frame; see `../detect_test/README.md`).
