# CoachVision (final year project)

CoachVision watches a person exercise through a camera, names the exercise, counts the reps and gives form feedback.
It runs MediaPipe Pose on each frame and works on the skeleton, using a small graph network (**EfficientGCN-B0**).

**10 exercises:** barbell biceps curl, chest fly machine, deadlift, lateral raise, leg raises, pull-up, push-up, squat,
tricep dips, tricep pushdown.

## Features

| Feature | How it works | Status |
|---|---|---|
| Exercise recognition | EfficientGCN-B0 on 19 body joints, 2-second windows, a label every 0.5 s | tested on held-out sets |
| Rep counting | R3b: repeating pattern in the model features, with a joint-angle fallback | average error 0.97 reps on development sets; **failed** its one Fit3D test (1.23, limit 1.0) |
| Form feedback | rule-based joint-angle checks for curl, squat and push-up, graded per rep, with a downloadable report | prototype; thresholds are provisional, not coach-certified, and accuracy is not measured |

## Results

| Model | Test set | Macro-F1 [95% CI] | Accuracy |
|---|---|---|---|
| **Final B1** (current default, 504 training clips) | 113 held-out clips | **0.982** [0.946, 1.000] | 0.982 |
| Final A2 (328 training clips) | 68 held-out clips | 0.891 [0.800, 0.950] | 0.868 |
| Final A2, on Fit3D (a different dataset) | 210 clips, 5 of the 10 exercises | 0.920 [0.903, 0.935] | 0.814 |

B1 and A2 were tested on different sets, so their scores cannot be compared. Each test set was opened once.

A2 was compared with four other models (the original EfficientGCN setup, CTR-GCN, ST-GCN and V-JEPA 2 video):
[`recognition_module/reports/COMPARISON.md`](recognition_module/reports/COMPARISON.md).

## Run the demo

Windows PowerShell. The repository is private, so log in with the GitHub CLI first (`gh auth login`).

```powershell
cd recognition_module
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python scripts/download_models.py      # model checkpoints and MediaPipe model, SHA-256 checked
$env:COACH_REPS_R3B = "1"              # R3b rep counter
$env:COACH_FORM = "1"                  # form feedback
python -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000. Tested with Python 3.11.9; details in
[`recognition_module/docs/SETUP.md`](recognition_module/docs/SETUP.md).

To label a video file without the demo: `python scripts/recognize.py --video my_clip.mp4 --device cpu`.

## Repository

| Folder | Contents |
|---|---|
| [`recognition_module/`](recognition_module/) | recognition, demo app, form rules (`src/form_rules/`), rep counter code, reports and results |
| [`rep_count_module/`](rep_count_module/) | description of the R3b rep counter and its limits |

Start with the [module README](recognition_module/README.md), the
[API description](recognition_module/docs/RECOGNITION_API.md) and the
[data card](recognition_module/docs/DATA_CARD.md).

## Known limitations

- Only 10 exercises and no "none" class: standing or walking can be labelled as a biceps curl.
- Side views are weaker (curl vs tricep pushdown), and push-ups filmed from behind fail.
- The rep counter counts false reps while a person stands still or walks.
- One person at a time.

Full list: [`recognition_module/docs/LIMITATIONS.md`](recognition_module/docs/LIMITATIONS.md).

## Licence and data

Code is MIT, except the CTR-GCN port (CC BY-NC 4.0). Model weights are CC BY-NC-SA 4.0 (research and non-commercial use
only). The final B1 weights must stay private, because the licence of one training dataset (CFRep) is not confirmed.
No videos, frames or skeletons are in this repository. See
[`THIRD_PARTY_NOTICES.md`](recognition_module/THIRD_PARTY_NOTICES.md).

## Credits

Team credits are in the [module README](recognition_module/README.md#credits). We thank our advisors
**Dr. Neelma Naz** and **Dr. Ayesha Kanwal**.
