# Final (frozen) A2 models (2026-11-21; trained, NOT yet evaluated; test set 9c5a1976 closed)

> Note (2026-11-25): written before the test run. These models were evaluated once in Stage 9
> (`results/stage_9_test/`); the SHA-256 values below are the ones `load_recognizer` checks.

Two EfficientGCN-B0 models trained on **all 328 A2 dev clips** (291 dev + 37 YouTube; no Instagram), no
validation fold, last epoch kept. Prediction rule chosen on dev (Stage 6, `../stage_6_sgkf_split/tta/`):
**option (d)** = windows at every frame (stride 1) + mirror averaging + average of the logits of these two models.

## Checkpoints (frozen)

| seed | file | SHA-256 |
|---|---|---|
| 0 | `final_a2_s0_last.pt` | `4bd0704b722c6a68edb150e9dcac0545a2960794b16e186fba0f88c69762e85b` |
| 1 | `final_a2_s1_last.pt` | `6aa30435251f38bac7281b4526297d6ebddf9dded533b461c1f0e41132609b88` |

Copied byte-for-byte from `workdir/research/final_a2_s{0,1}/last.pt` (hashes checked equal). 307,386 parameters,
10 classes (order in `run_config_s*.json` -> `classes`).

## Training
`run_final.ps1` (log `final_runs.log`; both runs exit 0, 6.9 and 6.4 min on the RTX 3080):

    python scripts/train_research.py --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv \
      --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json \
      --skeletons-root data/processed/skeletons_v2_dev_v3 --config configs/3001.yaml \
      --all-dev --seed {0,1} --out workdir/research/final_a2_s{seed} --epochs 35 --device cuda:0

- Same settings as the Stage 6 A2 runs: config 3001, 35 epochs, batch 16, world coords, pose[0], gate off,
  19 body joints, 30 fps, windows 60 / stride 15 (max 20 per training clip), mirror augmentation 0.5.
  Cache key `b2061fd1bf37` = the A2 runs' key.
- `--all-dev` (new, this commit): training set = every dev clip of the split (all folds' train + val; asserts the
  val folds cover the dev pool and no test clip is in it); no validation, only `last.pt`; refuses
  `--evaluate-test` / `--extra-train`. Normal runs unchanged. Tests: `tests/test_all_dev.py`.
- 328 clips / 3,295 training windows per epoch; train accuracy at epoch 35: 1.000 (s0), 0.9997 (s1).
- `run_config_s*.json` records git hash 872eaa2 = the commit before `--all-dev` was committed (the option was
  in the working tree); the training code is this commit's `scripts/train_research.py`.
- CPU smoke test first (3 steps, 1 epoch; output in a scratch folder, not kept).

## Skeleton provenance (checked before training, read-only)
- `data/processed/skeletons_v2_dev_v3` holds directory junctions, not copies: 291 -> `skeletons_v2/<same clip>`
  (0 mismatches), 37 -> `skeletons_v2_new_v3_train` (YouTube). So the dev skeletons in the two folders are the
  same files.
- MediaPipe `extraction` block of every frame JSON: dev 58,113 frames and test 11,134 frames all carry one
  identical block (pose_landmarker_heavy, IMAGE, num_poses 2, confidences 0.5, mediapipe 0.10.35, extraction code
  `ed8dc18`); YouTube 23,315 frames carry the same settings and model hash, extraction code `0fc6605`.
  For test clips only this field was read (no pose data, no labels, no predictions).

## Plan for the single test evaluation (not run; needs Rimsha's OK)
1. Check hash 9c5a1976; open the test set once through `TestSetGuard` (`split_dev_sgkf_v3_no_instagram.json`;
   writes the access log; a second evaluation is refused).
2. Test skeletons: the 68 clips are read from `data/processed/skeletons_v2` (the dev-only `skeletons_v2_dev_v3`
   has no test clips and stays that way). Same `build_clip` code and DataConfig as training; only the root path
   differs, which changes the cache folder name, not the processing.
3. **Rebuild-vs-cache check first:** rebuild a sample of dev clips from `skeletons_v2` and assert the arrays are
   identical to the training cache `b2061fd1bf37`; stop if not.
4. One pass, both checkpoints above, CPU or GPU: window logits at stride 1 (plain + mirrored) and stride 15 (plain).
   Report (d) = stride 1 + mirror + mean of the two models; and each seed alone at stride 15 without mirror
   (light version for the live app). Macro-F1 with bootstrap 95% CI, per-class F1, confusion matrix; compared with
   dev (d 0.935, current 0.916). No changes of any kind after seeing the test results.

## Files
`run_final.ps1`, `final_runs.log`, `final_a2_s{0,1}_last.pt`, `run_config_s{0,1}.json`, `train_log_s{0,1}.csv`.
