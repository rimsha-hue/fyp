# Stage 3: blind check of the quality gate and person selection

Purpose: measure, from human labels, how well (a) the quality gate separates correct from wrong skeletons and
(b) each person-selection method finds the exerciser, before either is used in training. No threshold is tuned by eye;
the labels decide. Made by `scripts/make_gate_check_sheet.py` (seed 0), scored by `scripts/eval_gate_check.py`.

| sheet | items | how sampled | label file | images |
|---|---|---|---|---|
| A (gate) | 200 = 100 accepted + 100 rejected, shuffled | random over all frames, pose[0], current gate (with lower-body masking) | `A_labels.csv` | `A_pages/page_01..17.jpg` |
| B (selection) | 100 frames with 2 detected poses | at most 2 random frames per clip (92 clips), then 100 at random | `B_labels.csv` | `B_pages/page_01..09.jpg` |

Population (`sheet_info.json`): 133,964 accepted and 3,040 rejected frames; 7,181 multi-person frames in 204 clips.
**Do not open `A_key.csv` or `B_key.csv` before labelling is finished** (they hold the gate verdict / clip names).

## Results (labelled 2026-10-23, one annotator; [`gate_check_results.json`](gate_check_results.json))

Labels: sheet A C 80 / P 111 / W 9 (no U); sheet B 1 = 63, 2 = 31, 0 = 6 (5 marked duplicates). CIs: bootstrap over clips.

**Quality gate** ("bad" = P or W; W alone is too rare, 9/200, to be useful):

| | value | 95% CI |
|---|---|---|
| precision (rejected frames that are bad) | **0.94** | 0.88-0.99 |
| bad rate among accepted frames | **0.26** | 0.17-0.36 |
| estimated recall (bad frames the gate rejects) | **0.076** | 0.055-0.112 |

By rejection reason (precision): spike 0.96 (n=68), bone_outlier 0.89 (27), tiny 1.0 (9), out_of_frame 1.0 (3).
Cross-tab: accepted 74 C / 24 P / 2 W; rejected 6 C / 87 P / 7 W.

- The gate is a **high-precision, low-recall filter**: what it rejects is almost always wrong (94%), but it removes
  only 3,040 frames (2.2%) and misses most bad frames.
- **About 27.5% of all detected frames (~37,700 of 137,004) are estimated to be at least partly wrong** (rough range
  18.5-37.6%, from the two samples weighted by population). Most errors are partial (P: a misplaced limb), not total
  garbage (W). Skeleton noise, not only missing frames, is a major property of this dataset.
- Accepted frames with a masked lower body: n = 5, all P (too few to conclude).

**Person selection** (multi-person frames only, 5% of frames; 100 frames from 92 clips):

| method | picked the labelled pose | right person (duplicates count) |
|---|---|---|
| pose[0] (MediaPipe order) | **0.63** (0.53-0.73) | 0.64 (0.54-0.74) |
| tracks, pose matching, no stitching | 0.52 (0.42-0.62) | 0.54 (0.44-0.63) |
| tracks, torso centre + stitching | 0.62 (0.53-0.71) | 0.64 (0.55-0.73) |

- Neither tracking variant beats pose[0]; the no-stitch variant is worse. On multi-person frames pose[0] is on the
  wrong person (or no-one is the exerciser) in about 36% of cases, i.e. roughly 2,600 frames (~1.9% of all frames).

**Decisions this supports:** keep pose[0] as the baseline selection (tracking adds complexity without measured gain);
the gate is worth only a cheap ablation (it removes few, mostly bad frames); the larger problem, ~27% partly wrong
skeletons, is not fixed by the gate.

**Limitations:** one annotator (no inter-rater agreement yet; a second annotator on a subset would give Cohen's kappa);
`P` is a judgement call; sheet B covers only frames with two detected poses.

## How to label

Open the page images (item id in the black bar of each tile) and type one value per item into the `label` column of
the CSV (Excel or any editor; save as CSV, UTF-8). The `note` column is optional (e.g. "split screen").

### Sheet A: is the drawn skeleton correct? (green lines, red dots)

| label | meaning | typical example |
|---|---|---|
| `C` | correct: every drawn joint is on the right body part of the exerciser (small offsets are fine) | squat, joints on knees/hips/ankles |
| `P` | partly wrong: the body is right, but at least one limb is clearly on the wrong place (e.g. a leg drawn through the bench, one arm swapped) | lying bench press, legs misplaced |
| `W` | wrong: skeleton tangled/garbage, on an object/photo/logo, or on another person (bystander, spotter) | skeleton on a weight plate |
| `U` | cannot tell (image too dark/blurred, person hidden) | |

Rules:
- Judge only the joints that are drawn. If the lower body is not drawn, that is the gate's masking; judge the upper body.
- Ignore the face (not drawn). Small jitter (a few pixels) is still `C`.
- Judge the person the skeleton is on: if it is a bystander instead of the exerciser, that is `W`.
- Use `U` sparingly; do not guess.

### Sheet B: which numbered pose is the exerciser?

Each tile shows every detected pose in its own colour with its number near the head (1 = green, 2 = magenta).

| label | meaning |
|---|---|
| `1`, `2` | the number of the pose that lies on the person doing the exercise |
| `0` | none of the drawn poses is on the exerciser (both on bystanders/objects, or the exerciser has no skeleton) |
| `U` | cannot tell who the exerciser is (e.g. two people demonstrating side by side, split screen) |

Rules:
- If both numbers sit on the same exerciser (duplicate), write the number of the better-fitting one.
- Choose by person, not by skeleton quality: a messy skeleton on the exerciser still counts as that number.

## After labelling

`python scripts/eval_gate_check.py --dir results/stage_3_gate_check` writes `gate_check_results.json`:
gate precision (share of rejected frames that are bad), bad rate among accepted frames, estimated recall (share of
all bad frames rejected, weighted by population), each with 95% CIs from a bootstrap over clips; "bad" is `W`
(strict) and `W`/`P` (lenient). Sheet B gives the accuracy of pose[0] and of the two track variants
(`tracks_pose_nostitch`, `tracks_centre_stitch`).
