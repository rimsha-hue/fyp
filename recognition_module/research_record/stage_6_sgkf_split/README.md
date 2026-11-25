# Stage 6: subject-wise, class-stratified dev folds with v3 as dev clips; A2 vs A3 (2026-11-20)

Validation only. The test set is unchanged and was not opened: the new split files copy the test list and
`test_sha256` of `results/stage_1b_class_subset/split/split.json` (9c5a1976..., checked at start and end);
`split.json` itself is not modified.

## Why
In the old folds the v3 clips were train-only, so they never helped measure the classes they were collected for, and
the val sets were uneven (lateral_raise 0 val clips in fold 0; squat/deadlift/dips 2-3 in several folds).

## New split (`scripts/build_split_sgkf.py`)
- Dev pool = all 291 dev clips of split.json + all 82 v3 clips (37 YouTube v2 + 45 Instagram) = 373 clips, 169 people.
- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`, groups = subject_id, y = the person's main class
  (5 people have clips of more than one class).
- Seed rule (fixed before looking): if a class has < 4 val clips in a fold, try seeds 0-9 and keep the highest
  min (tie -> lowest seed). **All 10 seeds give min 3** -> seed 0. **Accepted min = 3 clips per class per fold
  (Rimsha, 2026-11-20):** the limit comes from single-person groups (e.g. one person with 13 deadlift clips, one
  with 18 curl clips) that cannot be split across folds. Class counts are balanced; people per class per fold
  are not (several cells hold one person). Tables: `current_val_per_class_fold.csv` (old) and
  `val_per_class_fold.csv` (new, clips and people), `seed_search.csv`, `checks.json`.
- Checks: no person in more than one fold; 0 test people and 0 test clips in the dev pool; every pool clip in
  exactly one val fold; train/val disjoint.
- Files: `split_dev_sgkf_v3.json` (A3) and `split_dev_sgkf_v3_no_instagram.json` (A2 = the same folds with the 45
  Instagram clips removed from train AND val; YouTube clips are normal dev clips in both arms);
  `manifest_dev_v3.csv` (split manifest + v3 rows). Skeletons: `data/processed/skeletons_v2_dev_v3` (gitignored),
  one directory junction per dev clip (373; no test clip; nothing copied). No training-code change
  (`train_research.py` already takes `--split`, `--manifest`, `--skeletons-root`).

## Runs
`run_sgkf.ps1`: 2 arms x 5 folds x 2 seeds, 35 epochs, GPU, no augmentation flags, no `--extra-train`
(runs `workdir/research/s6_sgkf_{a2,a3}_s{seed}_f{fold}`, log `sgkf_runs.log`, 20/20 exit 0). CPU smoke test
for both arms first (fold 2: A2 262 train / 66 val, A3 299 / 74). Val clips per fold: A2 63-68, A3 72-76.

## Results (`a3_vs_a2/`, `scripts/compare_sgkf.py`)
Shared clips = the 328 clips in both arms' val sets (= all A2 val clips). Pooled = out-of-fold, each clip once
per seed; CI = bootstrap over clips (1000).

| | A2 | A3 |
|---|---|---|
| pooled macro-F1, own val, seed 0 | 0.922 [0.889, 0.950] (n 328) | 0.916 [0.884, 0.944] (n 373) |
| pooled macro-F1, own val, seed 1 | 0.909 [0.872, 0.939] | 0.922 [0.892, 0.947] |
| pooled macro-F1, **shared 328**, seed 0 | 0.922 [0.889, 0.950] | 0.906 [0.867, 0.934] |
| pooled macro-F1, **shared 328**, seed 1 | 0.909 [0.872, 0.939] | 0.918 [0.884, 0.946] |
| **shared, mean of seeds** | **0.9157** | **0.9118** (diff -0.004, paired CI [-0.027, +0.021]) |
| fold mean +/- sd, own val | 0.911 +/- 0.034 | 0.918 +/- 0.021 |
| fold mean +/- sd, shared | 0.911 +/- 0.034 | 0.911 +/- 0.032 |
| train-val gap (window) | 0.129 (train 0.999, val 0.870) | 0.121 (val 0.879) |

Per fold (seed mean, shared clips): A2 0.963 / 0.894 / 0.875 / 0.898 / 0.926; A3 0.950 / 0.901 / 0.874 / 0.892 / 0.936.

Per-class F1 on the shared clips (pooled, mean of seeds), A2 -> A3: **deadlift 0.919 -> 0.859 (-0.060)**,
leg_raises 0.938 -> 0.889 (-0.050), squat 0.920 -> 0.883, pull_up 0.939 -> 0.923, pushdown 0.924 -> 0.919;
up: chest fly 0.880 -> 0.920, dips 0.870 -> 0.904, lateral_raise 0.889 -> 0.920, push_up 0.965 -> 0.985,
curl 0.913 -> 0.917. On each arm's own val, A3 deadlift 0.908, squat 0.931, lateral_raise 0.918.

Confusion (shared clips, summed over seeds): errors 53 -> 54. New in A3: leg_raises -> squat 0 -> 6 (leg raises
_8/_11/_15, fold 4, both seeds), curl -> pull_up 2 -> 6, deadlift -> lateral_raise 0 -> 3 (deadlift_15/_18/_24,
fold 1 = the one-person 13-clip deadlift group), and more clips called deadlift (dips_4, squat_18/_19, pushdown
_32/_33). Fewer: lateral_raise -> chest fly 3 -> 0, tricep_dips -> push_up 3 -> 1, squat -> lateral_raise 4 -> 2.

## Decision (rule fixed before the runs, Rimsha)
Keep A3 if its shared-clip macro-F1 >= A2 - 0.005 AND no class drops by > 0.05 F1.
- shared macro-F1 0.9118 vs needed >= 0.9107: pass.
- largest class drop deadlift -0.060: **fail** (leg_raises -0.0495 just inside).

**-> keep A2 on the new folds.** The mean is a tie (paired CI spans 0); the Instagram clips help on their own
classes when they are scored (own-val A3 0.918 vs A2 0.911), but on the old clips they shift deadlift and squat
predictions: deadlift precision falls and one fold-1 deadlift person is partly called lateral_raise.
Note: the earlier Stage 4 result (old folds, v3 as train-only, c447fc0) passed its rule and adopted A3;
under these folds and this rule it does not.
