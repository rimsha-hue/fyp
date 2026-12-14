# Model files

The model files are not in git. They are assets of two GitHub Releases of this
repository: **`recognition-v1.1`** (final B1, the default) and **`recognition-v1.0`** (all others). Get them with:

```
python scripts/download_models.py           # final_b1 (the default) + MediaPipe pose model
python scripts/download_models.py --all     # all 12 checkpoints
python scripts/download_models.py --verify-only
```

The script saves each checkpoint where the code looks for it (`results/final_<model>/`) and stops with
"REFUSED" if a SHA-256 does not match this table.

| Model | File (Release asset) | Bytes | SHA-256 |
|---|---|---|---|
| EfficientGCN-B0 final B1 (**default**, `recognition-v1.1`), seed 0 | `final_b1_s0_last.pt` | 1,355,866 | `f3547086e3facb741a85d182fcf31d935007fd90cb6bfd50c2b3eef39405c41b` |
| EfficientGCN-B0 final B1 (`recognition-v1.1`), seed 1 | `final_b1_s1_last.pt` | 1,355,866 | `4d0ab36c4a76bd1d072274099730c86183ef3b2fb2aed5a452c74c37d3c39aea` |
| EfficientGCN-B0 final A2 (default of `recognition-v1.0`), seed 0 | `final_a2_s0_last.pt` | 1,355,866 | `4bd0704b722c6a68edb150e9dcac0545a2960794b16e186fba0f88c69762e85b` |
| EfficientGCN-B0 final A2, seed 1 | `final_a2_s1_last.pt` | 1,355,866 | `6aa30435251f38bac7281b4526297d6ebddf9dded533b461c1f0e41132609b88` |
| EfficientGCN original setup, seed 0 | `final_original_s0_last.pt` | 1,554,906 | `848fb0289e89ff05a3888d05f58e98cd88055f52040774c5a784091c6d2e3f26` |
| EfficientGCN original setup, seed 1 | `final_original_s1_last.pt` | 1,554,906 | `2fb5367418f474bc7d10aafe565ea3ce8bd585bdff2d78350c5f9fcb45806a17` |
| CTR-GCN, seed 0 | `final_ctrgcn_s0_last.pt` | 5,990,232 | `295a937401261be1b2f5def440a8ad87467c86d7ba2d3061fff585be324ae3b2` |
| CTR-GCN, seed 1 | `final_ctrgcn_s1_last.pt` | 5,990,232 | `a57d79f48e2ad3e5497c0b4d02b56fed4e7227eda5860f82a8d0804d859ae9b6` |
| ST-GCN, seed 0 | `final_stgcn_s0_last.pt` | 12,400,394 | `4a109063e95ee2add39dba7bb6a556ec2b143d0cad9cefa4a01d4cd03e7e26ce` |
| ST-GCN, seed 1 | `final_stgcn_s1_last.pt` | 12,400,394 | `a695adedbc52eb52f8d73d8dbd25b15875dd7112b232513462654906310d2be0` |
| V-JEPA 2 attentive probe, seed 0 | `final_vjepa2_s0_last.pt` | 197,402,136 | `cf3cc0dc7f58146762b6824e84309db596ddd1386b78c7fee15f3f12dc22761e` |
| V-JEPA 2 attentive probe, seed 1 | `final_vjepa2_s1_last.pt` | 197,402,136 | `89c00f9652c9c06974feb750e0f7b696129b54f5b31ccd852c49bcf5eb0fa615` |
| MediaPipe Pose Landmarker heavy (Google, Apache 2.0; downloaded from Google, not the Release) | `models/pose_landmarker_heavy.task` | 30,664,242 | `64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b` |

The run settings, training logs and README of each model are in `results/final_<model>/`.

The V-JEPA 2 **backbone** (ViT-L, `facebook/vjepa2-vitl-fpc64-256` on Hugging Face, MIT licence) is not
ours and is not in the Release; `scripts/vjepa2_features.py` downloads it from Hugging Face. The Release
holds only our trained probe.

**Licence of all checkpoints: CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike), research /
non-commercial use only; anything built from them must use the same licence.** They were trained on
third-party videos (see the README, "Licences", and `docs/DATA_CARD.md`). The CTR-GCN checkpoints are
also bound by CTR-GCN's own CC BY-NC 4.0 licence.
