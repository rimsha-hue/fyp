# Setup

## Environment used for every reported number

| Item | Version |
|---|---|
| OS | Windows 11 Pro (build 26200) |
| Python | 3.11.9 |
| PyTorch | 2.6.0+cu124 (CUDA 12.4, cuDNN 9.1.0) |
| GPU (training, GPU numbers) | NVIDIA GeForce RTX 3080 Laptop GPU, 16 GB |
| CPU (CPU speed check) | 11th Gen Intel Core i9-11900H, 8 cores / 16 threads |
| MediaPipe | 0.10.35, `pose_landmarker_heavy` (float16, version 1), runs on the CPU |
| Other packages | exact versions in [`../requirements.txt`](../requirements.txt) |

## Install

Run everything from inside `recognition_module/`.

```
python -m venv .venv
.venv\Scripts\activate                     # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python scripts/download_models.py          # final_b1 checkpoints + MediaPipe model, SHA-256 checked
python scripts/download_models.py --all    # also final_a2 and the 4 comparison models (~440 MB in total)
```

`download_models.py` saves the checkpoints in `results/final_<model>/` (where the code expects them) and the
pose model in `models/`. It refuses any file whose SHA-256 differs from the table in `models/README.md`.
While the repository is private, it needs the GitHub CLI logged in (`gh auth login`) or `GITHUB_TOKEN`.

## Run

```
python scripts/recognize.py --video my_clip.mp4 --device cpu          # sets + labels, as a table
python -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port 8000   # live server (see docs/RECOGNITION_API.md)
python -m pytest tests                                                 # tests that need no local data run anywhere
```

## Data (not shipped)

Videos, frames and skeletons are not in this repository (see `docs/DATA_CARD.md`). Code that needs them
expects the layout below, relative to `recognition_module/`:

| Path | What |
|---|---|
| `data/raw/videos/<class>/<video>` | source videos |
| `data/processed/frames/<class>/<video>/frame_*.jpg` | extracted frames |
| `data/processed/skeletons_v2*/<class>/<video>/frame_*.json` | MediaPipe skeletons (v2 extraction) |
| `data/fit3d/` or env `FIT3D_ROOT` | your own Fit3D copy (Stage 10 only; licence: non-commercial, request it yourself) |
| `../external/` or env `EXTERNAL_ROOT` | clones of the CTR-GCN and ST-GCN repos (only for `tests/test_model_ports.py`) |

Without the data, `demo_app/tests` are not collected and the data parts of `tests/test_inference.py` are
skipped, each with the reason printed.

## Notes

- The server binds to `127.0.0.1` (this computer only). Exposing it to a phone on the local network
  (`--host 0.0.0.0`) is a deployment decision, not done here.
- MediaPipe tries to send anonymous usage logs to Google ("clearcut uploader" messages in the console).
  Check this against your privacy requirements before deployment.
