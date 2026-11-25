# Stage 2 ablations (10 classes, 5-fold CV, validation only)

Every ablation changes ONE thing against the current base and runs all 5 folds of
`../stage_1b_class_subset/split/split.json` (test set closed). Decision metric: 5-fold paired comparison of
the last-epoch clip macro-F1 (never the best epoch, never test). A change is a gain only if it is better in
>= 4 of 5 folds and the mean gain exceeds the sd of the per-fold differences; a change that is not worse by the
same rule may become the base (Rimsha, 2026-10-28). Per-fold files: `<ablation>/fold<k>/`; summary:
`<ablation>/folds.csv`, `summary.json`, `metrics_pooled_last.json`, `per_class_f1.csv`, `confusion_summed_*.csv`
(`scripts/summarise_folds.py`).

Baseline (`../stage_2_baseline_10cls/`): config 3001, 70 epochs, v2 skeletons, pose[0], no gate, V = 19.
Last epoch: clip top-1 0.910 +/- 0.029, macro-F1 0.906 +/- 0.047 (pooled 0.911 / 0.919). Ledger row 5.

## A1: 35 epochs (cosine schedule ends at 35) - 2026-10-28, run by Claude on the RTX 3080

Same settings, `--epochs 35` (about 5 min per fold).

| fold | base macro-F1 | A1 macro-F1 | diff | base top-1 | A1 top-1 | A1 best epoch | A1 window gap |
|---|---|---|---|---|---|---|---|
| 0 | 0.919 | 0.919 | 0.000 | 0.930 | 0.930 | 19 | 0.129 |
| 1 | 0.832 | 0.732 | **-0.100** | 0.875 | 0.804 | 10 | 0.202 |
| 2 | 0.908 | 0.909 | +0.001 | 0.902 | 0.902 | 15 | 0.125 |
| 3 | 0.961 | 0.959 | -0.002 | 0.949 | 0.949 | 7 | 0.116 |
| 4 | 0.911 | 0.911 | 0.000 | 0.897 | 0.897 | 15 | 0.145 |
| mean +/- sd | 0.906 +/- 0.047 | 0.886 +/- 0.088 | -0.020 +/- 0.045 | 0.910 | 0.896 +/- 0.056 | 13 +/- 5 | 0.143 +/- 0.035 |

Pooled out-of-fold (last): top-1 0.897 [0.843, 0.940], macro-F1 0.906 [0.832, 0.943]. Ledger row 6.

- Clip top-1 is identical in 4 folds; fold 1 loses 4 clips (curl_6 -> pushdown, pull up_25 -> curl,
  tricep dips_3 -> deadlift, tricep dips_4 -> curl); fold 2 gains tricep dips_7, fold 3 changes curl_54's wrong
  label. Macro-F1: worse in 2 folds, better in 1, equal in 2.
- **Verdict by the rule: not worse** (worse in only 2/5 folds, mean loss 0.020 < sd 0.045) -> **A1 (35 epochs)
  is the new base**, which also halves GPU time.
- Caveats: the point estimate is lower (-0.020) and driven by one fold; halving the epochs did **not** reduce
  overfitting (train accuracy still 1.00 at epoch 35; window gap 0.143 vs 0.125), it only compressed the
  schedule. The run-to-run (seed) noise of a fold is unknown, so differences of a few clips may be noise.

## Planned next (each vs the new base, one change at a time)

Labels renamed 2026-11-11: "A2" in the ledger now means the Stage 4 baseline (A1 + new data v2, ledger row 7),
so these planned ablations are "plan-A2".."plan-A6".

| id | flags (defaults keep the base) |
|---|---|
| plan-A2 | `--joint-noise 0.02 --joint-drop 0.05` (training-only joint noise and dropout; velocity/bones recomputed) |
| interp | `--max-gap 30` (interpolate interior gaps up to 30 frames instead of masking; new cache) |
| plan-A3 | `--rotate-deg 15 --scale-aug 0.1` |
| H | `--hands` (V = 25 with wrist/hand points; new cache) |
| plan-A4..plan-A6 | `--weight-decay 5e-4`, `--drop-prob 0.4`, `--label-smoothing 0.1` |
