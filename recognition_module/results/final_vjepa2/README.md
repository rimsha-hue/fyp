# Final (frozen) V-JEPA 2 probes (2026-11-22; trained, NOT yet evaluated; test set 9c5a1976 closed)

Two attentive probes on the frozen V-JEPA 2 ViT-L encoder. They were trained on **all 328 A2 dev clips** (291
dev and 37 YouTube; no Instagram) from the cached Stage 8 dev features. There was no validation, and the last
epoch was kept. The recipe is the same as in the Stage 8 fold runs (`../stage_8_video/`).

## Checkpoints (frozen; probe only)

| Seed | File | SHA-256 |
|---|---|---|
| 0 | `final_vjepa2_s0_last.pt` | `cf3cc0dc7f58146762b6824e84309db596ddd1386b78c7fee15f3f12dc22761e` |
| 1 | `final_vjepa2_s1_last.pt` | `89c00f9652c9c06974feb750e0f7b696129b54f5b31ccd852c49bcf5eb0fa615` |

- **Not in git.** Each file is 197 MB (49,346,570 fp32 parameters), over GitHub's 100 MB per-file limit.
  - The files stay on disk in this folder, ignored by exact name in `.gitignore`.
  - The originals are also in `workdir/research/final_vjepa2_s{0,1}/last.pt`.
  - Any copy must match the SHA-256 values above.
- The files are byte-for-byte copies of those originals; the hashes were checked equal.
- 10 classes; the class order is under `classes` in `run_config_s*.json`.
- **Encoder: not saved here.** It is Hugging Face `facebook/vjepa2-vitl-fpc64-256`, revision
  `b3c1679b7c34d3255ef3547f27c7b226aefab26f` (MIT, frozen, 303.9 M parameters).

## Training

`scripts/run_final_arms.ps1 vjepa2`, log in `final_runs.log`. Both runs exited 0, after 18.9 min each on the
RTX 3080, with a peak of 4.18 GB.

    python scripts/train_vjepa2_probe.py --all-dev --seed {0,1} --device cuda:0 \
      --out workdir/research/final_vjepa2_s{seed}

**Recipe.**
- The authors' SSv2 ViT-L probe: 4 blocks, 16 heads, AdamW, cosine schedule to 0, fp16, 20 epochs.
- One fixed head: lr 3e-4, weight decay 0.8. Batch 16.
- Epoch e uses cached augmented draw e from `workdir/research/s8_vjepa2_feats/train/` (the features were
  reused, not recomputed).

**Training data.**
- 328 clips, giving 21 steps per epoch and 420 steps in total. (The fold runs had about 262 clips and 340
  steps; the number of epochs is fixed by the recipe.)
- Training accuracy at the last epoch was 0.9787 (s0) and 0.9695 (s1).

**`--all-dev` (new in this commit).**
- The training list is `train_research.all_dev_fold(split)`. It asserts that the validation folds cover the
  dev pool and that no test clip is in it.
- No validation prediction is made; the run saves `last.pt` only.
- `--fold` and `--all-dev` cannot be combined.
- On CPU only, the fp16 features are cast to float (CPU smoke tests). The GPU path is unchanged.
