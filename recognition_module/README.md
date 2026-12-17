# CoachVision: exercise recognition module

CoachVision recognises which gym exercise a person is doing from the camera, every 0.5 seconds.
It runs MediaPipe Pose on each frame and classifies the body's movement (19 joints, 2-second windows) with a small
graph network, **EfficientGCN-B0**, into 10 exercises.

## Headline results

**Default model since `recognition-v1.1`: EfficientGCN-B0 final B1** (504 training clips). On a new held-out set of 113
clips, opened once: macro-F1 **0.982 [0.946, 1.000]**, accuracy **0.982**. The set is small and different from the one below,
so the numbers must not be compared (`results/final_b1/README.md`).

The table below is the model comparison of `recognition-v1.0`. Its shipped model was **EfficientGCN-B0 final A2** with prediction **option (d)** (every window + its mirror image,
averaged over 2 seed models). The test set (68 clips) was held out and opened once.

| Model | Params | Dev macro-F1 (5-fold CV) | **Test macro-F1 [95% CI]** | Test acc | **Fit3D acc** (other dataset) |
|---|---|---|---|---|---|
| **EfficientGCN-B0 final A2 (shipped in v1.0)** | 0.30 M | 0.935 | **0.891 [0.800, 0.950]** | 0.868 | **0.814** |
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
python scripts/download_models.py                       # final B1 checkpoints + MediaPipe model (SHA-256 checked)
python scripts/recognize.py --video my_clip.mp4 --device cpu
python -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port 8000     # live server and demo page
```

`recognize.py` prints the exercise sets it found (label, confidence, start and end time). The server offers
`POST /api/recognize` and a live WebSocket `/ws`; the messages are described in `docs/RECOGNITION_API.md`.
Details: `docs/SETUP.md`.

## For Ali and Mudassir: run the demo

1. Install as in the Quickstart (once). The repo is private, so log in first: `gh auth login`.
2. Get the model files: `python scripts/download_models.py`. It takes **`final_b1_s0_last.pt`** and **`final_b1_s1_last.pt`**
   from the Release **`recognition-v1.1`**, and the MediaPipe pose model from Google, and checks every SHA-256.
   By hand: put the two `.pt` files in `results/final_b1/`. You do not need the files of `recognition-v1.0`.
3. Start it (Windows PowerShell, from `recognition_module/`), then open http://127.0.0.1:8000 :

```powershell
$env:COACH_REPS_R3B = "1"        # new rep counter; leave this line out for the old heuristic
$env:COACH_FORM = "1"            # form feedback for all 10 exercises
python -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port 8000
```

| Switch | Default | What it does |
|---|---|---|
| `COACH_REPS_R3B=1` | off | the final B1 models and the `reps_new` messages on `/ws/demo`. The R3b counter itself only runs with `COACH_REPS_CYCLES=0` or on `/test` (average error 0.97 reps on the clips it was tuned on; live use not validated) |
| `COACH_REPS_GATE=1` (needs R3B) | off | **demo only:** ends a set after 5 s without real movement. It failed its own check on the development clips; see `results/stage_11_reps/R3B_GATE_DEMO_EXCEPTION.md` |
| `COACH_FORM=1` | off | form feedback per rep for all 10 exercises: one cue at a time, report at the end |
| `COACH_FORM_STRICT=1` | off | only the 8 form checks that passed on at least 8 new people; without it the "trial" checks are active too |
| `COACH_REPS_CYCLES=0` | on | switches the full-cycle rep counter (the shown count) off and goes back to R3b / the old heuristic |
| Countdown 3 / 10 / 15 s | 10 s | on the start screen; reps count only after it |

- The right half of the page stays empty: the reference videos are not shipped.
- **Ali:** the app should use `/ws` or `/api/recognize` ([docs/RECOGNITION_API.md](docs/RECOGNITION_API.md)). Only the model and
  `model_version` changed, not the messages. What the demo pages do: [docs/UI_HANDOFF_for_Ali.md](docs/UI_HANDOFF_for_Ali.md).
- **Mudassir:** the rep counter is described in [`../rep_count_module/`](../rep_count_module/).
- The model files are **CC BY-NC-SA 4.0**: research / non-commercial use only, same licence for anything built from them.

## Documents

| Document | What it covers |
|---|---|
| [docs/RECOGNITION_API.md](docs/RECOGNITION_API.md) | inputs, outputs, statuses, set events, HTTP and WebSocket API |
| [reports/models/efficientgcn_final_a2.md](reports/models/efficientgcn_final_a2.md) | final A2, the model of `recognition-v1.0`: training, results, errors, verdict |
| [reports/models/](reports/models/) | one report per model: `efficientgcn_original.md`, `ctrgcn.md`, `stgcn.md`, `vjepa2_probe.md` |
| [reports/COMPARISON.md](reports/COMPARISON.md) | all 5 models side by side; ties vs real differences; skeleton vs video |
| [docs/UI_HANDOFF_for_Ali.md](docs/UI_HANDOFF_for_Ali.md) | what the demo pages do: states, rep count, messages, limits |
| [results/final_b1/README.md](results/final_b1/README.md) | the default model: training, test result, checksums |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | data sources, clip counts, skeleton extraction, what is not shipped |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | what the model cannot do well |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | one command per stage, decision rules; the test set is spent |
| [docs/SETUP.md](docs/SETUP.md) | versions, install, data layout |
| [deploy/README.md](deploy/README.md) | deploying the server (AWS EC2, HTTPS, tokens) and connecting the React Native app |
| [models/README.md](models/README.md) | model files (GitHub Releases `recognition-v1.1` and `recognition-v1.0`) and SHA-256 |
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

### Reps, exercise check and form feedback (Stage 18)

- **Rep counter** (`src/live/cycle_counter.py`, `cycles.yaml`): a rep is a full there-and-back movement of the exercise's own joint.
  Standing still, walking up to the camera and doing another exercise do not count; the page says why a movement was not counted.
  Error on new people 0.74 reps per set (R3b 0.99). Needs at least 8 frames per second.
- **Exercise check** (`src/inference/motion_check.py`): the model cannot see whether the body or the hands move, so it called overhead
  press a pull-up. The check uses the picture to say "not sure" there, and swaps squat and deadlift when the movement rules the
  label out. In auto-detect the set now follows the model when it stays sure of another exercise for 2 s.
- **Form** (`src/form_rules/grade.py`, `rules.yaml`): each rep is **valid full**, **form-failed** (full range, a form check fails),
  **partial** = half rep (range missed by more than 10 degrees; shown, **not counted**) or **unverified** (not enough visible, or cut off by the end of the recording). One cue at a time,
  by priority, not the same one twice within 5 s. The report (HTML) shows every check.

**No limit is approved by a coach, and nothing here measures how many real faults are caught.** Results, per class and per check:
[results/stage_18_live_fixes/README.md](results/stage_18_live_fixes/README.md).

| exercise | id | cue | fails when | views | status |
|---|---|---|---|---|---|
| Squat | SQ1 | Go a bit lower | smallest knee angle > 100° | side, diagonal, front | trial |
| Squat | SQ2 | Push your knees out | knee distance / ankle distance at the bottom < 0.8 | front | trial |
| Squat | SQ3 | Keep your chest up | trunk lean at the bottom > 50° (diagonal 60°), or > 40° and 10° more than your own earlier good reps | side, diagonal | trial |
| Squat | SQ4 | Sit back, knees too far past your toes | knee ahead of the toe / shin length > 0.35 | side, diagonal | trial |
| Squat | SQ5 | Set your feet about shoulder width | foot distance / shoulder width outside 0.9-2.1 | front, diagonal | trial |
| Deadlift | DL1 | Stand tall at the top | largest hip angle < 119° | side, diagonal | active |
| Deadlift | DL2 | Lift chest and hips together | hips' share of the way up minus the shoulders', after a third of the lift > 0.64 | side | trial |
| Deadlift | DL3 | Keep the bar close | wrist to mid-foot / trunk length > 1.25 | side | trial |
| Push-up | PU1 | Keep your body straight | shoulder-hip-ankle angle < 138° | side | trial |
| Push-up | PU2 | Lower your chest more | smallest elbow angle > 90° | side, diagonal | trial |
| Push-up | PU3 | Tuck your elbows in, do not flare them | upper arm to trunk at the bottom > 60° | side, diagonal, front | trial |
| Lateral raise | LR4 | Raise your arms to shoulder height | hands more than 0.2 trunk lengths below the shoulders at the top; not counted | side, diagonal, front | trial |
| Lateral raise | LR1 | Stop at shoulder height | upper arm to trunk at the top > 120.5°; not counted | diagonal, front | trial |
| Lateral raise | LR2 | Keep your body still | change of the trunk lean > 20° | side, diagonal | trial |
| Lateral raise | LR3 | Raise both arms evenly | height difference of the hands in the picture > 0.25 trunk lengths | front | trial |
| Curl | BC1 | Keep elbows by your sides | upper arm to trunk > 69.5° | side, diagonal, front | active |
| Curl | BC2 | Don't swing your body | change of the trunk lean > 38.5° (front 58.5°) | side, diagonal, front | active |
| Curl | BC3 | Curl all the way up | smallest elbow angle > 86.5° | side, diagonal, front | active |
| Curl | BC4 | Lower the bar further | largest elbow angle < 126° | side, diagonal, front | active |
| Chest fly | CF1 | Bring your hands together | smallest hand distance / shoulder width > 1.45 | diagonal, front | active |
| Chest fly | CF2 | Move both arms evenly | left-right difference of the upper arms > 35° | front | active |
| Leg raises | LG1 | Keep your legs straight | knee angle < 114° | side, diagonal | logged only |
| Leg raises | LG2 | Raise your legs higher | smallest shoulder-hip-ankle angle > 111° | side, diagonal | logged only |
| Dips | TD1 | Lower a little more | smallest elbow angle > 113.5° | side, diagonal | trial |
| Dips | TD2 | Straighten your arms | largest elbow angle < 123° | side, diagonal | trial |
| Pull-up | PL1 | Pull higher | nose below the hands at the top > 0 | side, diagonal, front | trial |
| Pull-up | PL2 | Fully straighten your arms | largest elbow angle < 137° | side, diagonal, front | trial |
| Pull-up | PL3 | Avoid swinging | change of the hip angle > 19° | side | logged only |
| Pushdown | TP1 | Pin your elbows | upper arm to trunk > 53° | side, diagonal | logged only |
| Pushdown | TP2 | Fully straighten your arms | largest elbow angle < 135°; under 130° not counted | side, diagonal | active |
| Pushdown | TP3 | Stand upright | trunk lean > 36.5° | side | logged only |

BC4, TD2 and PL2 are also judged against the person's own straight arm in the set: more than 15° short gives the cue, more than 25° short
is a half rep.

Views by the angle of the shoulder line: front below 25°, diagonal 25-60°, side above 60°. A check in another view, or with hidden
joints, is "not assessable" and is skipped. "Trial" = tested on fewer than 8 new people; "logged only" = in the report, never a cue.
