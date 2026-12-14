# Final B1 models (default since recognition-v1.1)

EfficientGCN-B0, the same architecture, preprocessing and prediction rule (option d) as `../final_a2/`, trained on more
data. Frozen on 2026-12-12, before the test below was opened.

| seed | Release asset (`recognition-v1.1`) | bytes | SHA-256 |
|---|---|---|---|
| 0 | `final_b1_s0_last.pt` | 1,355,866 | `f3547086e3facb741a85d182fcf31d935007fd90cb6bfd50c2b3eef39405c41b` |
| 1 | `final_b1_s1_last.pt` | 1,355,866 | `4d0ab36c4a76bd1d072274099730c86183ef3b2fb2aed5a452c74c37d3c39aea` |

- **Training:** 504 development clips (the 328 of A2 + 176 new), 6,567 windows per epoch, 35 epochs, last epoch, one run
  per seed. Settings: `run_config_s*.json`; logs: `train_log_s*.csv`.
- **Test (a new held-out set, opened once on 2026-12-13, 113 clips):** macro-F1 **0.982 [0.946, 1.000]**, accuracy
  **0.982 [0.952, 1.000]** (111 of 113). It is small: 5 to 16 clips per class; squat and deadlift come from 3 people in
  one gym. It is a different test set from the one of A2 (0.891), so the two numbers are **not** a comparison. The set is
  spent: it cannot be used to choose a model.
- The clips, their ids and the per-clip predictions are not shipped.
- **Licence of the checkpoints: CC BY-NC-SA 4.0**, research / non-commercial use only. 24 training clips come from CFRep,
  whose licence is **not confirmed**: keep these weights private (`docs/DATA_CARD.md`).
