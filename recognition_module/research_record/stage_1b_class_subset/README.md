# Stage 1b: 10-class subset (scope change, 2026-10-28)

The research pipeline now works on 10 of the 22 classes. The choice uses only data properties
(clips, draft subject IDs, missing/rejected frames, flagged clips); **no accuracy, F1 or confusion
numbers** were used.

Table: [`data/metadata/class_selection_table.csv`](../../data/metadata/class_selection_table.csv), made by
`scripts/make_class_selection_table.py` (v2 skeletons; gate = default `QualityConfig`, pose[0], lower-body
masking; 3,040 of 137,004 detected frames rejected). Subject IDs in the table are the unreviewed draft.
`mostly_unusable_clips` (> 50% of frames without pose or gate-rejected) is an automatic proxy for close-up /
partial-body clips. The gate's recall for bad frames is low (0.08, `../stage_3_gate_check/`), so
`gate_rejected_pct` is a lower bound.

## Rule (written down before choosing)

1. common gym exercises;
2. clearly different movements (at most one of bench / incline / decline press, at most one curl type);
3. at least ~20 clips and ~8 different subject IDs;
4. lower bad/missing-frame rates (`bad_or_missing_pct`; then fewer split-screen / mostly-unusable clips;
   then a lower largest-ID share).

## Applying it

- Rule 3 removes decline_bench_press (12 clips), hammer_curl (19 clips, 7 IDs), hip_thrust (18),
  plank (7), romanian_deadlift (14), russian_twist (13) and shoulder_press (17, borderline).
- Rule 2 + 4: of the presses, incline (20.7% bad/missing) beats bench (24.4%), but both are far worse
  than every other candidate, so neither is in the top 10; the only curl left is barbell curl.
- Rule 4 ranking of the rest gave: lateral_raise, t_bar_row, squat, deadlift, chest_fly_machine,
  leg_raises, tricep_dips, pull_up, push_up, tricep_pushdown (next: leg_extension, lat_pulldown,
  barbell_biceps_curl). pull_up and lat_pulldown are the same vertical-pull movement (rule 2), so at most
  one of them.

## Decision (Rimsha, 2026-10-28)

**Swap: t_bar_row out, barbell_biceps_curl in**, by rule 1 and rule 3: t_bar_row is less common and sits
at the 8-ID minimum (draft IDs, which can only fall after review); barbell curl is very common
(62 clips, 25 draft IDs, 9.7% bad/missing).

**Final 10 classes:** lateral_raise, squat, deadlift, chest_fly_machine, leg_raises, tricep_dips, pull_up,
push_up, tricep_pushdown, barbell_biceps_curl.

**Excluded clip:** leg raises_13 (split screen, `data/metadata/known_issues.csv`).

| class | clips | draft IDs | largest-ID share % | no-pose % (v2) | gate-rejected % | bad+missing % | split-screen / mostly-unusable |
|---|---|---|---|---|---|---|---|
| lateral_raise | 37 | 10 | 27.0 | 0.2 | 0.4 | 0.6 | 0 / 0 |
| squat | 29 | 13 | 20.7 | 0.8 | 1.5 | 2.3 | 0 / 0 |
| deadlift | 32 | 12 | 40.6 | 1.2 | 1.2 | 2.4 | 0 / 0 |
| chest_fly_machine | 28 | 18 | 21.4 | 1.0 | 1.4 | 2.4 | 0 / 0 |
| leg_raises | 21 | 11 | 28.6 | 1.9 | 1.1 | 2.9 | 1 / 0 |
| tricep_dips | 20 | 11 | 15.0 | 3.0 | 2.3 | 5.2 | 0 / 1 |
| pull_up | 26 | 14 | 15.4 | 2.9 | 3.3 | 6.1 | 0 / 1 |
| push_up | 56 | 25 | 16.1 | 4.7 | 1.9 | 6.5 | 0 / 0 |
| tricep_pushdown | 50 | 21 | 10.0 | 5.1 | 1.8 | 6.8 | 0 / 1 |
| barbell_biceps_curl | 62 | 25 | 17.7 | 8.1 | 1.7 | 9.7 | 0 / 6 |

Watch: deadlift has one draft ID with 41% of its clips (consecutive segments of one source video).

## Automatic subject IDs (conservative, over-merging) - 2026-10-28

Decision (Rimsha): instead of a manual review, make `data/metadata/subjects.csv` automatically from the
unedited prefill draft (backup: `data/metadata/subjects_draft_backup.csv`, hash = `../stage_1_subjects/subjects_draft.sha256`),
preferring over-merging, and clear `check_me`. `scripts/auto_merge_subjects.py`; thresholds fixed in the script
before any split was made:

| rule | merge two draft IDs when | links v1 | links v2 |
|---|---|---|---|
| R0 source | consecutive segments of one source video (already in the draft) | - | - |
| R1 sheet | group pair on a merge sheet with group-average similarity >= 0.77 (= all 60 sheet pairs); v2: same class only | 60 | 45 |
| R2 nn1 | video and its nearest video, similarity >= 0.80 (clustering cut; 95% of proven same-source pairs are >= 0.896); v2: same class only | 8 | 6 |
| R3 adjacent | neighbouring clip numbers, same class, similarity >= 0.80, any camera view / resolution / fps | 5 | 5 |
| R4 channel | same class and same watermark / gym sign / wall text | 1 | 1 |

- **v1** (commit 9defbce): R1/R2 across classes, 302 draft IDs -> 228.
- **v2 (current, option B):** R1/R2 within the same class only, 302 -> **245** IDs.

Every edge: `auto_merge_log.csv`; `subjects_auto.sha256` stamps the written file (hand edits are detected).
subjects.csv itself is not committed. Reason for B: a person seen in train doing one exercise and in test doing
another cannot help the model predict the label, while same-class person/gym matches can (all of those are
kept). v1's cross-class sheet links (0.77-0.79; "cannot be decided from thumbnails" in Stage 1) chained exercises
into large IDs. The 11 IDs that still span classes come from the draft clustering groups themselves (largest 14
clips); among the 10 classes only one ID spans two of them.

## Subject-wise split v1 (replaced before any training; kept for the record)

Manifest from v2 audit + `skeletons_rel_v2` + video hashes (`split/manifest.csv`; no duplicate video or
skeleton hashes). Validity rule: <= 70% no-pose frames, >= 16 frames, flags unreadable / no_skeleton /
split_screen excluded. Test = one of 5 StratifiedGroupKFold folds by subject (seed 0); dev = 5 train/val folds.
Valid: 359 clips, 119 IDs; test 71 clips / 24 IDs (test_sha256 cb586b24...).

Problem: v1 merges chained exercises: A005 (34 clips, 6 classes) and A001 (26 clips, 5 classes), mostly from R1
sheet pairs at 0.77-0.79 joining different exercises (23 of 25 cross-class links). A005 was the ONLY test
subject for lateral_raise and tricep_dips; push_up and leg_raises also had one test subject.

## Subject-wise split v2 (current; options B + C, 2026-10-28, before any training)

Test set replaced with `--allow-new-test`; the reason is stored in `split/split.json` and `split_summary.json`
(`new_test_reason`; `replaced_test_sha256` = cb586b24...). New `test_sha256` = 9c5a1976...

- **C:** >= 2 IDs per class in test. Seeds 0..49 are tried in order (`src/research/split.py`, `max_seed_tries`);
  the test fold is the first seed with a qualifying fold (**seed 31**; the only qualifying fold in 50 seeds).
  Data properties only, no model results.
- **Dev folds:** 5 StratifiedGroupKFold folds (seed 0), **no val constraint**. A >= 2-IDs-per-class val
  constraint is impossible for 5 or 3 folds (after test, lateral_raise has 5 dev IDs; 3 x 2 = 6 needed);
  2 folds would meet it but halve the training data, so Rimsha chose 5 folds and flags instead.

Excluded: leg raises_13 (split screen), barbell biceps curl_20 (> 70% no-pose). Valid: 359 clips, 127 IDs;
**test 68 clips / 25 IDs**, dev 291 clips. Leakage checks pass (subjects disjoint test/dev and train/val in all
5 folds; every valid clip assigned once).

Camera views F/S/O = front_or_back / side / oblique (automatic hint, not hand-checked).

| class | IDs | largest-ID % | test clips / IDs | test F/S/O | dev clips / IDs | dev F/S/O | fold0 train clips / IDs, F/S/O | fold0 val clips / IDs, F/S/O |
|---|---|---|---|---|---|---|---|---|
| barbell_biceps_curl | 21 | 29.5 | 11 / 4 | 2/5/4 | 50 / 17 | 39/7/4 | 32 / 16, 21/7/4 | 18 / **1**, 18/0/0 |
| chest_fly_machine | 15 | 21.4 | 6 / 2 | 1/0/5 | 22 / 13 | 16/1/5 | 18 / 10, 13/1/4 | 4 / 3, 3/0/1 |
| deadlift | 12 | 40.6 | 5 / 3 | 0/3/2 | 27 / 9 | 16/7/4 | 23 / 7, 16/3/4 | 4 / 2, 0/4/0 |
| lateral_raise | 7 | 27.0 | 5 / 2 | 3/0/2 | 32 / 5 | 27/1/4 | 32 / 5, 27/1/4 | **0 / 0** |
| leg_raises | 9 | 30.0 | 4 / 3 | 2/0/2 | 16 / 6 | 6/2/8 | 14 / 4, 5/2/7 | 2 / 2, 1/0/1 |
| pull_up | 13 | 15.4 | 6 / 3 | 5/1/0 | 20 / 10 | 17/1/2 | 16 / 8, 14/1/1 | 4 / 2, 3/0/1 |
| push_up | 15 | 19.6 | 12 / 2 | 4/6/2 | 44 / 13 | 21/17/6 | 36 / 10, 15/16/5 | 8 / 3, 6/1/1 |
| squat | 10 | 31.0 | 5 / 2 | 5/0/0 | 24 / 8 | 12/7/5 | 18 / 7, 8/7/3 | 6 / **1**, 4/0/2 |
| tricep_dips | 9 | 20.0 | 4 / 2 | 0/0/4 | 16 / 7 | 6/5/5 | 13 / 6, 6/2/5 | 3 / **1**, 0/3/0 |
| tricep_pushdown | 17 | 16.0 | 10 / 2 | 0/6/4 | 40 / 15 | 11/24/5 | 32 / 12, 10/18/4 | 8 / 3, 1/6/1 |

All folds: `split/split_per_class.csv`; flags: `split/split_flags.txt`.

| fold | val clips | val IDs | classes in val | val classes with 1 ID | train clips |
|---|---|---|---|---|---|
| 0 | 57 | 18 | **9 (no lateral_raise)** | barbell_biceps_curl, squat, tricep_dips | 234 |
| 1 | 56 | 19 | 10 | chest_fly_machine, lateral_raise, leg_raises, pull_up, squat | 235 |
| 2 | 61 | 24 | 10 | deadlift, leg_raises | 230 |
| 3 | 59 | 21 | 10 | chest_fly_machine, lateral_raise, leg_raises, push_up, tricep_dips | 232 |
| 4 | 58 | 21 | 10 | lateral_raise, leg_raises, pull_up, squat, tricep_dips | 233 |

**Flags (open):**
- No class has fewer than 6 IDs (lateral_raise 7).
- 20 of 49 val (fold, class) cells have one ID; fold 0 val has no lateral_raise clips at all.
- One ID holds > 40% of a class in every test class (2-4 IDs each; e.g. push_up 11 of 12 test clips are one
  ID) and in dev deadlift (A079 = the deadlift_10-24 source video, 13 of 27). Per-class test numbers will be
  dominated by 1-2 people.
- Camera views are unbalanced in places (chest fly test 5 of 6 oblique; lateral raise dev 27 of 32 front).

## Reproduce

    python scripts/make_class_selection_table.py --force
    python scripts/auto_merge_subjects.py
    python scripts/build_manifest.py --subjects data/metadata/subjects.csv \
        --audit results/stage_0b_v2/audit_per_video.csv --rel-root data/processed/skeletons_rel_v2 \
        --hash-videos --out results/stage_1b_class_subset/split/manifest.csv
    python scripts/make_subject_split.py --manifest results/stage_1b_class_subset/split/manifest.csv \
        --out results/stage_1b_class_subset/split/split.json \
        --exclude-flags unreadable no_skeleton split_screen \
        --classes lateral_raise squat deadlift chest_fly_machine leg_raises tricep_dips pull_up push_up \
                  tricep_pushdown barbell_biceps_curl \
        --min-ids-test 2 --folds 5 --seed-tries 50 \
        --allow-new-test --reason "<as in split_summary.json>"
    python scripts/split_report.py --split results/stage_1b_class_subset/split/split.json \
        --manifest results/stage_1b_class_subset/split/manifest.csv
