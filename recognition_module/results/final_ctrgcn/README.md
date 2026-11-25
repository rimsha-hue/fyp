# Final (frozen) CTR-GCN models (2026-11-22; trained, NOT yet evaluated; test set 9c5a1976 closed)

Two CTR-GCN models (port in `src/research/models/ctrgcn.py`) were trained on **all 328 A2 dev clips** (291 dev
and 37 YouTube; no Instagram). There was no validation fold, and the last epoch was kept. The recipe is the
same as in the Stage 7 fold runs (`../stage_7_model_comparison/`).

## Checkpoints (frozen)

| Seed | File | SHA-256 |
|---|---|---|
| 0 | `final_ctrgcn_s0_last.pt` | `295a937401261be1b2f5def440a8ad87467c86d7ba2d3061fff585be324ae3b2` |
| 1 | `final_ctrgcn_s1_last.pt` | `a57d79f48e2ad3e5497c0b4d02b56fed4e7227eda5860f82a8d0804d859ae9b6` |

- The files are byte-for-byte copies of `workdir/research/final_ctrgcn_s{0,1}/last.pt`; the hashes were
  checked equal.
- Each model has 1,427,768 parameters and 10 classes. The class order is under `classes` in
  `run_config_s*.json`.

## Training

`scripts/run_final_arms.ps1 ctrgcn`, log in `final_runs.log`. Both runs exited 0, after 55.9 and 65.0 min on
the RTX 3080.

    python scripts/train_research.py --model ctrgcn --epochs 65 --batch 16 \
      --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv \
      --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json \
      --skeletons-root data/processed/skeletons_v2_dev_v3 --all-dev --seed {0,1} \
      --out workdir/research/final_ctrgcn_s{seed} --device cuda:0

- The recipe is the authors' NW-UCLA config: SGD Nesterov, lr 0.1, batch 16, 65 epochs, lr ×0.1 at epoch 50,
  5 warm-up epochs, weight decay 1e-4.
- Input: one 9-channel stream (joint, velocity and bone xyz), 19 body joints, 60-frame windows with stride 15
  (at most 20 per clip), and mirror augmentation 0.5.
- Each epoch has 328 clips, or 3,295 training windows. Training accuracy at the last epoch was 0.9982 (s0) and
  0.9988 (s1).
- `--all-dev` asserts that the validation folds cover the dev pool and that no test clip is in it. It also
  refuses `--evaluate-test`.
- The `git_hash` 632c846 in `run_config_s*.json` is the commit before this one. `train_research.py` did not
  change between the two.

Licence: CTR-GCN is CC BY-NC 4.0, so it is for non-commercial use only.
