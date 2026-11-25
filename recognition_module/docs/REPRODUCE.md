# Reproduce the results

One command (or run file) per stage. Run everything from inside `recognition_module/` after `docs/SETUP.md`.
The `.ps1` run files are PowerShell; on Linux/macOS run the `python` line inside them directly.

> **The test set is spent.** It was opened once, on 2026-11-22 (`results/stage_9_test/test_access_log.md`).
> Do **not** use it again to choose a model, an option, a threshold or a setting. Any new choice must be made on
> the dev folds or on **new** recordings. `scripts/eval_test_final.py` refuses a second opening
> (`TestSetGuard`); do not patch that guard.

**Seeds:** every training run uses seeds 0 and 1, and the last epoch is kept (no checkpoint is picked on
validation). GPU training is not bit-for-bit deterministic, so expect small differences (CIs are about +-0.03).

**Data:** you need the data first (`docs/DATA_CARD.md`). Without the YouTube clips you can rebuild everything on
the Kaggle clips alone, but the numbers will differ from ours.

## Stage by stage

| # | Stage | Command | Output |
|---|---|---|---|
| 1 | Frames from videos | `python src/pipeline/extract_all_exercises.py --dataset-dir data/raw/videos --frames-root data/processed/frames --no-default-skip` | `data/processed/frames/<class>/<video>/frame_*.jpg` |
| 2 | Skeletons (MediaPipe v2 settings) | `python scripts/download_models.py` (pose model), then `python scripts/extract_v2_parallel.py --workers 6 --model heavy --running-mode IMAGE --confidence 0.5 --out-root data/processed/skeletons_v2` | per-frame JSON with the `extraction` block |
| 3 | Split (already shipped) | `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json` is the split we used. To rebuild it: `python scripts/build_split_sgkf.py --v3 research_record/stage_4_new_data_v3/extra_train_manifest_v3.csv --out results/stage_6_sgkf_split --link-root` (needs the YouTube skeletons in `data/processed/skeletons_v2_new_v3_train`) | 5 person-grouped folds + the held-out test list; `data/processed/skeletons_v2_dev_v3` (links) |
| 4 | EfficientGCN A2, 5-fold CV | `powershell research_record/stage_6_sgkf_split/run_sgkf.ps1` (the `a2` loop: 5 folds x 2 seeds, 35 epochs) | `workdir/research/s6_sgkf_a2_s{seed}_f{fold}` |
| 5 | Option (d) on dev (Stage 6) | `python scripts/eval_tta.py --out results/stage_6_sgkf_split/tta --device cuda:0` | options a-d; rule below |
| 6 | Comparison models, 5-fold CV (Stage 7) | `powershell results/stage_7_model_comparison/run_models.ps1 original ctrgcn stgcn` | 30 runs (about 11 h on the RTX 3080) |
| 7 | Score all skeleton arms (Stage 7) | `python scripts/eval_models.py --out results/stage_7_model_comparison --device cuda:0`; size and speed: `python scripts/bench_models.py --out results/stage_7_model_comparison --device cuda:0` | `summary.csv`, `per_class_f1.csv`, `bench.json` |
| 8 | V-JEPA 2 (Stage 8) | `powershell results/stage_8_video/run_vjepa2.ps1` (feature cache + 10 probes), then `python scripts/eval_models.py --arms efficientgcn vjepa2 --out results/stage_8_video --device cuda:0` and `python scripts/bench_vjepa2.py --out results/stage_8_video --device cuda:0` | about 5 h 20 min (2 h 38 min features + 2 h 41 min probes); feature cache 71.5 GB |
| 9 | Final models (all 328 dev clips) | `powershell results/final_a2/run_final.ps1`; `powershell scripts/run_final_arms.ps1 original stgcn vjepa2 ctrgcn` | `workdir/research/final_*_s{0,1}/last.pt` (ours: Release assets, SHA-256 in `models/README.md`) |
| 10 | Test (Stage 9) | **Spent. Do not run.** The saved results are in `results/stage_9_test/`. The script was `scripts/eval_test_final.py`. | - |
| 11 | Fit3D, out of domain (Stage 10) | `python scripts/eval_fit3d.py check --device cuda:0`, then `clips`, `frames`, `python scripts/extract_v2_parallel.py --workers 6 --frames-root workdir/research/s10_fit3d/frames --out-root workdir/research/s10_fit3d/skeletons`, `vjepa2 --device cuda:0`, `predict --device cuda:0`, `score` (needs `FIT3D_ROOT`) | `results/stage_10_fit3d/` |
| 12 | CPU speed (Stage 12) | `python scripts/bench_recognition_cpu.py` (CPU, about 15 min); GPU reference: `--device cuda:0 --parts 1,2,3` | `results/stage_12_recognition_export/` |
| 13 | Figures and tables | `python scripts/make_paper_figures.py` (reads only saved results) | `reports/figures/` |

To check the frozen models without retraining: `python scripts/download_models.py --all --verify-only` (SHA-256),
then `python -m pytest tests demo_app/tests`.

## Decision rules (written down before each run)

| Experiment | Rule fixed in advance | Result | Source |
|---|---|---|---|
| Any change from Stage 5 on | keep a change only if pooled macro-F1 stays within 0.005 of the base and no class drops by more than 0.05 F1 (Stage 6 added a deadlift false-positive limit) | - | `research_record/SUMMARY_research_pipeline.md` |
| A3 (+45 Instagram clips) vs A2, new folds | keep A3 if its macro-F1 >= A2 - 0.005 AND no class drops by > 0.05 F1 | deadlift -0.060: fail, keep A2 | `research_record/stage_6_sgkf_split/README.md` |
| Prediction option (b, c, d vs a) | adopt the simplest of b < c < d with macro-F1 >= a + 0.01, no class drop > 0.05, deadlift false positives <= 2.0 % of windows and clips | only (d) passes: 0.9351 | `research_record/stage_6_sgkf_split/tta/README.md` |
| Stage 7 / 8 comparisons | every arm with its authors' recipe, no tuning on our folds, last epoch, same scoring code | no arm significantly better on dev | `results/stage_7_model_comparison/README.md`, `results/stage_8_video/README.md` |
| Stage 9 test | EfficientGCN (d) is the adopted model; its test macro-F1 is the headline; the other arms are comparisons; nothing changed after seeing the results; one opening only | 0.891 [0.800, 0.950] | `results/stage_9_test/TEST_PLAN.md` |
| Stage 10 Fit3D | class mapping and clip rules fixed before any prediction; no model, option, mapping or clip rule changed after the predictions are seen | accuracy 0.814 | `results/stage_10_fit3d/PLAN.md` |

The full history of experiments (including the rejected ones) is in `research_record/` (start with
`SUMMARY_research_pipeline.md` and `RESULTS_LEDGER.md`).
