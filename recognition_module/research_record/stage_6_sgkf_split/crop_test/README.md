# Crop test: second MediaPipe pass on a person crop, 45 Instagram clips (2026-11-21)

No training; no new dependencies; test set 9c5a1976 closed (checked at start and end).

## What was done
`scripts/crop_reextract.py` (functions in `src/research/crop.py`, tests `tests/test_crop.py`):
- Person box per frame = landmark box of the existing primary pose in `skeletons_v2_new_v3_train`
  (pose[0]; for deadlift_11 c1/c2 the baked tracked person).
- Gap-filled, rolling median 15 + mean 9 frames; square crop with 25 % margin (person ~67 % of the
  crop height); resized to 512 px.
- MediaPipe heavy, IMAGE, num_poses 2, confidence 0.5 (same as the original pass). The pose nearest the
  crop centre is kept; landmarks mapped back to original-frame coordinates; visibility kept.
- Written to a NEW folder `data/processed/skeletons_v2_new_v3_crop` (gitignored; nothing overwritten).
- Same JSON format plus a `crop` block.
- Speed (`crop_speed.json`): 22,371 frames in 697 s with 8 CPU workers = 32 frames/s in total,
  4.7 frames/s per worker (heavy model, including JPEG read and JSON write). The first clip ran as a
  smoke test at 10.4 frames/s on one worker. MediaPipe Python has no GPU delegate on Windows, so there
  is no RTX 3080 number.

`scripts/compare_crop_quality.py`: the same quality metrics as the deadlift diagnosis (19 body joints,
primary pose). The "old" values reproduce `../deadlift_diag/quality_by_clip.csv` (asserted).

## Rule (fixed by Rimsha before the run)
"Cleaner" if the Instagram deadlift median jitter drops by >= 30 % AND the median % of low-visibility
joints does not increase. If cleaner, propose the A3-crop training run; if not, stop.

## Result: NOT cleaner -> stop (no training proposed)

Median per clip, old -> crop:

| group | clips | jitter (image) | jitter (world) | low-vis joints % | lower-body low-vis % | body height |
|---|---|---|---|---|---|---|
| deadlift | 15 | 0.0279 -> 0.0245 (**-12.2 %**) | 0.061 -> 0.059 | 9.28 -> 9.13 | 12.3 -> 13.0 | 0.38 -> 0.38 |
| lateral_raise | 9 | 0.0188 -> 0.0198 | 0.040 -> 0.043 | 12.7 -> 4.5 | 26.9 -> 9.9 | 0.65 -> 0.62 |
| squat | 21 | 0.0180 -> 0.0161 | 0.047 -> 0.040 | 11.9 -> 13.1 | 12.5 -> 11.0 | 0.56 -> 0.57 |
| all Instagram | 45 | 0.0236 -> 0.0210 | 0.050 -> 0.048 | 11.1 -> 11.8 | 13.4 -> 11.0 | 0.50 -> 0.50 |

- Jitter drop 12.2 % < 30 % -> FAIL. Low-vis 9.28 -> 9.13 % -> OK.
- Only 1 of the 15 deadlift clips drops >= 30 % (deadlift_05_c2, 0.032 -> 0.019).
- Body height in the frame cannot change with a crop (it is a property of the video); listed for completeness.
- Leaving out deadlift_03, _06 and _11 (0.039-0.255 before), the Instagram deadlifts were 0.020-0.034
  before and stay about the same after (0.018-0.036). Other deadlifts have a median of 0.015 and the other
  Instagram classes 0.018. A tighter crop does not close that gap, so it is probably not mainly a resolution
  problem; camera angle and motion blur are other candidates (not tested).

## Where the crop hurt (sheets/)
- **squat_01**: when the plate hides the lifter at the bottom of the rep, the old box shrinks; the crop
  then holds a background person (t=88) or no body (t=176). Missing frames 2.5 -> 25 %.
- **deadlift_11_c1**: jitter 0.042 -> 0.161. The lifter is tracked in the sampled frames, but bystanders
  stand inside the large crop. Some frames likely take the wrong person or a mixed skeleton.
- A crop built from the first pass inherits its failures exactly where help was needed. A real fix needs an
  independent person detector/tracker (the YOLO + ByteTrack plan), not boxes from MediaPipe's own output.

## Files
- `crop_extraction.csv`, `crop_extraction.log`, `crop_speed.json`: extraction per clip and speed.
  In the csv, `new_present` for deadlift_05_c2 is 0 because the smoke test had already written its 201
  frames (`skipped_existing`). They all have a pose (missing 0 %; see the quality table).
- `quality_by_clip_old_vs_new.csv`, `quality_by_class_old_vs_new.csv`, `rule.json`.
- `sheets/`: deadlift_05 c1-c3, deadlift_11 c1-c2, and the 3 squat clips with the highest old jitter
  (squat_20, squat_01, squat_12). Left = old pass (red); right = crop pass (green; crop box blue);
  grey dots = joint visibility < 0.5.
