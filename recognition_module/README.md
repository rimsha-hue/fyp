# CoachVision: exercise recognition module

CoachVision recognises which gym exercise a person is doing from the camera, every 0.5 seconds.
It runs MediaPipe Pose on each frame and classifies the body's movement (19 joints, 2-second windows) with a small
graph network, **EfficientGCN-B0**, into 10 exercises.

## Headline results

The shipped model is **EfficientGCN-B0 final A2** with prediction **option (d)** (every window + its mirror image,
averaged over 2 seed models). The test set (68 clips) was held out and opened once.

| Model | Params | Dev macro-F1 (5-fold CV) | **Test macro-F1 [95% CI]** | Test acc | **Fit3D acc** (other dataset) |
|---|---|---|---|---|---|
| **EfficientGCN-B0 final A2 (shipped)** | 0.30 M | 0.935 | **0.891 [0.800, 0.950]** | 0.868 | **0.814** |
| EfficientGCN, original setup | 0.35 M | 0.924 | 0.908 | 0.882 | 0.857 |
| CTR-GCN | 1.43 M | 0.933 | 0.878 | 0.868 | 0.810 |
| ST-GCN | 3.08 M | 0.893 | 0.813 | 0.809 | 0.781 |
| V-JEPA 2 + probe (video) | 353 M | 0.941 | 1.000 (see warning) | 1.000 | 0.800 |

Sources: `results/stage_7_model_comparison/`, `results/stage_8_video/`, `results/stage_9_test/summary.csv`,
`results/stage_10_fit3d/summary.csv`; full table with CIs in `reports/figures/table_comparison.md`.
The skeleton models are statistically tied with each other except ST-GCN (worse). V-JEPA 2's perfect test score
comes with a warning: it is weaker on clips from new places and on Fit3D, so it most likely uses scene and
equipment cues (`reports/COMPARISON.md`).

![Comparison](reports/figures/fig_comparison.png)

**10 exercises:** barbell_biceps_curl, chest_fly_machine, deadlift, lateral_raise, leg_raises, pull_up, push_up,
squat, tricep_dips, tricep_pushdown.

## Quickstart

```
cd recognition_module
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python scripts/download_models.py                       # final A2 checkpoints + MediaPipe model (SHA-256 checked)
python scripts/recognize.py --video my_clip.mp4 --device cpu
python -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port 8000     # live server and demo page
```

`recognize.py` prints the exercise sets it found (label, confidence, start and end time). The server offers
`POST /api/recognize` and a live WebSocket `/ws`; the messages are described in `docs/RECOGNITION_API.md`.
Details: `docs/SETUP.md`.

> **Rep counting in `demo_app/` is a temporary heuristic** (joint-angle thresholds in `demo_app/backend/reps.py`).
> It only exists for the demo page. The real rep counting module will be [`../rep_count_module/`](../rep_count_module/).

## Documents

| Document | What it covers |
|---|---|
| [docs/RECOGNITION_API.md](docs/RECOGNITION_API.md) | inputs, outputs, statuses, set events, HTTP and WebSocket API |
| [reports/models/efficientgcn_final_a2.md](reports/models/efficientgcn_final_a2.md) | **our final model**: training, results, errors, verdict |
| [reports/models/](reports/models/) | one report per model: `efficientgcn_original.md`, `ctrgcn.md`, `stgcn.md`, `vjepa2_probe.md` |
| [reports/COMPARISON.md](reports/COMPARISON.md) | all 5 models side by side; ties vs real differences; skeleton vs video |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | data sources, clip counts, skeleton extraction, what is not shipped |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | what the model cannot do well |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | one command per stage, decision rules; the test set is spent |
| [docs/SETUP.md](docs/SETUP.md) | versions, install, data layout |
| [models/README.md](models/README.md) | model files (GitHub Release `recognition-v1.0`) and SHA-256 |
| [research_record/](research_record/) | the full research history, including rejected experiments (start with `SUMMARY_research_pipeline.md`) |
| `scripts/make_paper_figures.py` | rebuilds every figure and table in `reports/figures/` from the saved results |

## Folder layout

```
configs/         EfficientGCN-B0 config (3001)
src/             models, preprocessing, datasets, inference API (src/inference/recognize.py)
scripts/         training, evaluation, CLI, benchmarks, downloads, figures
demo_app/        live server (FastAPI) and demo pages
tests/           tests (data-dependent ones skip without local data)
models/          README + downloaded MediaPipe model (not in git)
results/         final model settings and the saved results the reports cite (stages 6-12)
reports/         model reports, comparison, figures and tables
research_record/ history of every stage (text only; sources pseudonymised)
```

## Licences

| What | Licence | Why |
|---|---|---|
| Our code | **MIT** (`LICENSE`) | free to use with credit |
| EfficientGCN code (`src/model/` and its utilities) | MIT, Yi-Fan Song (notice kept in `LICENSE`) | original licence |
| CTR-GCN port (`src/research/models/ctrgcn.py`) | **CC BY-NC 4.0**, non-commercial (own header) | the original CTR-GCN licence |
| **All model weights** (GitHub Release) | **CC BY-NC-SA 4.0, research / non-commercial use only; adaptations under the same licence** | they were trained on third-party videos: the Kaggle dataset is CC BY-NC-SA 4.0 (its "ShareAlike" term asks that adaptations keep the same licence) and the YouTube clips belong to their creators, so we cannot give more rights than we received |
| Other third-party parts | their own licences | see `THIRD_PARTY_NOTICES.md` |

No videos, frames, skeletons or Fit3D data are in this repository (`docs/DATA_CARD.md`).

## Credits

- **Rimsha Mahmood** (`rimsha-hue`): research pipeline, model comparison, evaluation, inference API, reports.
- **Ali Haider** (`Ale-ey`): the original EfficientGCN pipeline and configuration (`src/model`, `src/reader`,
  `src/scheduler`, `src/utils.py`, `configs/3001.yaml`, frame extraction in `src/pipeline`) and the preparation of
  the Kaggle dataset.
- **ekhdaisolabellatev-eng**: `src/dataset/` (feeder and graphs) and part of the skeleton extraction.
- Third-party code and data: `THIRD_PARTY_NOTICES.md`. File-by-file credits are listed there.

## Acknowledgements

We thank our advisors **Dr. Neelma Naz** and **Dr. Ayesha Kanwal** for their guidance.

## Citation

See `CITATION.cff`.
