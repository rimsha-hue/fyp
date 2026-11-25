# Final (frozen) ST-GCN models (2026-11-22; trained, NOT yet evaluated; test set 9c5a1976 closed)

Two ST-GCN models (port in `src/research/models/stgcn.py`) were trained on **all 328 A2 dev clips** (291 dev
and 37 YouTube; no Instagram). There was no validation fold, and the last epoch was kept. The recipe is the
same as in the Stage 7 fold runs (`../stage_7_model_comparison/`).

## Checkpoints (frozen)

| Seed | File | SHA-256 |
|---|---|---|
| 0 | `final_stgcn_s0_last.pt` | `4a109063e95ee2add39dba7bb6a556ec2b143d0cad9cefa4a01d4cd03e7e26ce` |
| 1 | `final_stgcn_s1_last.pt` | `a695adedbc52eb52f8d73d8dbd25b15875dd7112b232513462654906310d2be0` |

- The files are byte-for-byte copies of `workdir/research/final_stgcn_s{0,1}/last.pt`; the hashes were
  checked equal.
- Each model has 3,079,406 parameters and 10 classes. The class order is under `classes` in
  `run_config_s*.json`.

## Training

`scripts/run_final_arms.ps1 stgcn`, log in `final_runs.log`. Both runs exited 0, after 11.1 and 11.3 min on
the RTX 3080.

    python scripts/train_research.py --model stgcn --epochs 80 --batch 16 \
      --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv \
      --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json \
      --skeletons-root data/processed/skeletons_v2_dev_v3 --all-dev --seed {0,1} \
      --out workdir/research/final_stgcn_s{seed} --device cuda:0

- The recipe is the authors' NTU-xsub config, with the learning rate scaled to batch 16:
  - lr 0.025 for 80 epochs, ×0.1 at epochs 10 and 50;
  - weight decay 1e-4, dropout 0.5, edge importance on.
- Input: the same 9-channel stream, windows and mirror augmentation as CTR-GCN.
- Each epoch has 328 clips, or 3,295 training windows. Training accuracy at the last epoch was 0.9863 (s0) and
  0.9860 (s1).
- The `git_hash` 632c846 in `run_config_s*.json` is the commit before this one. `train_research.py` did not
  change between the two.
