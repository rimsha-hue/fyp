# Final (frozen) models of Ali's original EfficientGCN setup (2026-11-22; trained, NOT yet evaluated; test set 9c5a1976 closed)

Two models of Ali's setup, run through `scripts/train_original_sgkf.py`, which calls his own code. They were
trained on **all 328 A2 dev clips** (291 dev and 37 YouTube; no Instagram). There was no evaluation set, and
the last epoch was kept. The settings are the same as in the Stage 7 fold runs
(`../stage_7_model_comparison/`).

## Checkpoints (frozen)

| Seed | File | SHA-256 |
|---|---|---|
| 0 | `final_original_s0_last.pt` | `848fb0289e89ff05a3888d05f58e98cd88055f52040774c5a784091c6d2e3f26` |
| 1 | `final_original_s1_last.pt` | `2fb5367418f474bc7d10aafe565ea3ce8bd585bdff2d78350c5f9fcb45806a17` |

- The files are byte-for-byte copies of `workdir/research/final_orig_s{0,1}/last.pt`; the hashes were checked
  equal.
- Each model has 351,000 parameters and 10 classes. The class order is under `classes` in
  `run_config_s*.json`.

## Training

`scripts/run_final_arms.ps1 original`, log in `final_runs.log`. Both runs exited 0, after 4.6 and 4.5 min on
the RTX 3080.

    python scripts/train_original_sgkf.py train --all-dev --seed {0,1} --device cuda:0 \
      --out workdir/research/final_orig_s{seed}

**His setup.**
- Input: his relative coordinates (`data/processed/skeletons_rel_a2`, made by `prepare` in Stage 7), with all
  33 MediaPipe joints.
- Each whole clip is resampled to 300 frames, then to 150.
- Features: his joint, velocity and bone features. Graph: `gym-xsub`.
- Config 3001: SGD lr 0.05, batch 8, 70 epochs, cosine schedule with 10 warm-up epochs.
- No windows and no mirror augmentation.

**Training data.**
- His low-pose filter (pose ratio < 0.3, training only) dropped 0 of the 328 clips.
- Training accuracy at epoch 70 was 1.000 for both seeds.

**`--all-dev` (new in this commit).**
- The training list is `train_research.all_dev_fold(split)`. It asserts that the validation folds cover the
  dev pool and that no test clip is in it.
- There is no evaluation set and no mirror file, and the run saves `last.pt` only.
- Per-fold runs are unchanged. It is tested in `tests/test_all_dev.py`.
