# Stage 6 diagnosis: why A3 over-predicts deadlift (2026-11-20; no training, test set not read)

Inference only (CPU) with the saved `last.pt` of the 20 Stage 6 runs on their val windows
(`scripts/diagnose_deadlift.py`; posture part `scripts/diagnose_deadlift_posture.py`).

## Files
- `windows.csv`: every val window (A2/A3, both seeds): prediction, p(deadlift), p(true), source frames,
  % present, % body joints low-visibility (< 0.5) or missing. `windows_posture.csv` adds upright %.
- `target_clips.csv`: A3 false deadlifts and missed deadlifts, with A2 on the same clips.
- `sheets/`: skeleton overlays, 4 frames per window (A3 seed 0; red = predicted deadlift).
  `timelines/`: p(deadlift) and p(true) per window over time, A2 vs A3.
- `quality_by_clip.csv`, `quality_groups.csv`: missing frames, low-visibility joints, jitter (median |2nd
  difference| / body height, image coords), body height as a fraction of the frame, portrait.
- `deadlift_people.csv`, `deadlift_train_share.csv`: deadlift clips/windows per person; share per fold.
- `window_pred_deadlift_pct_by_true_class.csv`, `posture_by_clip.csv`.

## Findings
1. **Broken skeletons go to deadlift.** 8 of A3's 11 false deadlift clip predictions on the shared clips come from
   4 clips of 2 people: tricep dips_3/_4 (A223) and tricep pushdown_32/_33 (A241). All 4 are back views with the
   legs out of frame, so MediaPipe makes the leg joints up (lower body 49-75 % low-visibility); jitter 0.15-0.44
   vs class medians 0.01-0.04; A3 gives p(deadlift) 0.9-0.99 on their windows. Non-deadlift windows > 50 %
   low-vis/missing: called deadlift 2.5 % (A2) -> 8.1 % (A3). Instagram deadlifts are the noisiest deadlift group
   (jitter 0.028 vs 0.015, body 0.38 vs 0.70 of frame height, 100 % portrait, 12/15 oblique).
2. **Deadlift share of training windows doubles**: 5.6 % (A2) -> 10.9 % (A3), ~60 % of it Instagram; curl 9.5 ->
   7.7, dips 12.0 -> 9.7, pushdown 9.9 -> 8.1. Deadlift window recall unchanged (90.2 vs 90.5 %); non-deadlift
   windows called deadlift 1.6 % -> 3.0 % (curl 1.2 -> 4.5, dips 7.3 -> 12.4, pushdown 0.3 -> 1.1).
3. **Fold-1 recall loss = one person.** A079 has 13 deadlift clips (16 % of all deadlift windows). In fold 1 it is
   in val and A3's deadlift training is 70 % Instagram (oblique, portrait) while A079 is a high front view:
   deadlift_15/_18/_24 -> lateral_raise. Clean skeletons; a view mismatch, not over-prediction.
4. Standing/setup frames: weak evidence only (false deadlift 4.1 % in the first third of clips vs 2.4 % middle;
   mostly-upright windows 9-17 % in A3 vs 0-1 % in A2, 402 windows; the upright detector is crude).

## Next (Rimsha, 2026-11-20)
Fixes 1-3 tested one at a time on A3 (quality gate, cap 40 windows per person per class, class-weighted loss);
see `../fixes/`.
