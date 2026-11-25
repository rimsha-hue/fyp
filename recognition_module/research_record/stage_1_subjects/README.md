# Stage 1: draft subject-group suggestions (helper for manual labelling)

**Suggestions only.** The final `subject_id` of every video is decided by hand in `data/metadata/subjects.csv`.
Made by `scripts/suggest_subject_groups.py` (CPU, ImageNet ResNet-50 features, no face model; embeddings cached in
`data/processed/cache_research/video_embeddings.npz`).

Per video, 6 frames with a v2 pose: a person-crop descriptor (body, clothes) and a full-frame descriptor (gym, set,
overlays/watermarks); similarity = mean of the two cosines; average-linkage clustering at similarity 0.80.

## Result (2026-10-23)

651 videos -> **303 groups** (160 with 2+ videos, 143 single videos; largest 13). 290 groups contain one exercise
class, 13 span 2-3 classes. 201 videos are marked low confidence (143 singletons + 58 with a small margin to the next
group). 743 group pairs have similarity 0.70-0.80 and are listed as possible merges (473 across different classes).

Spot checks: G001 (13 deadlift clips), G002 (11 barbell curl clips) and G006 (hammer curl + tricep pushdown) each show
one person in one gym. Merge candidates are mixed: M003 (push-up_41-47) is one man split into two groups (merge);
M001 (tricep dips_1 vs _2) looks like two people in different gyms; M006 (lateral raise vs hammer curl / tricep
pushdown) cannot be decided from thumbnails.

**Finding for the paper:** many clips are consecutive segments cut from one source video (same person, same session,
e.g. barbell biceps curl_14-17 and _30-36, deadlift_10-24). The original video-level `gym-xsub` split put such
siblings in both train and eval, which is direct leakage and a likely reason the Stage 0 accuracy (88.7%) is optimistic.

## Files

| file | use |
|---|---|
| `data/metadata/subjects_suggestions.csv` | per video: `suggested_subject_id`, group size, confidence, margin, 3 most similar videos (`nn1..nn3` + similarity), camera-view hint |
| `group_sheets/G###.jpg` | one thumbnail per video of each group (max 30) |
| `low_confidence.csv` | videos to check individually |
| `merge_candidates.csv` | group pairs that may be the same person (sorted by similarity) |
| `merge_sheets/M###_Gxxx_Gyyy.jpg` | top 60 pairs side by side (top row group A, bottom row group B) |

## Suggested workflow

1. Open `subjects_suggestions.csv` next to your `subjects.csv`, sorted by `suggested_subject_id`.
2. For each group sheet: if every thumbnail is the same person, give all those videos one `subject_id`; otherwise split.
3. Check `low_confidence.csv`; the `nn1..nn3` columns name the most similar videos, a good place to look for the
   same person.
4. Go through `merge_sheets/` (top 60 pairs): merge if the same person, including across exercises. The remaining
   pairs in `merge_candidates.csv` are lower priority.
5. Rule: if unsure whether two videos show the same person, give them the same ID.
