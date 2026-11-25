"""Download MediaPipe Pose Landmarker model into ../models/."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

MODELS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


def download(model: str, out_dir: Path) -> Path:
    if model not in MODELS:
        raise ValueError(f"Unknown model '{model}'. Choose from: {list(MODELS)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"pose_landmarker_{model}.task"
    if out_path.exists():
        print(f"Already exists: {out_path}")
        return out_path

    url = MODELS[model]
    print(f"Downloading {model} model...\n  {url}")
    urllib.request.urlretrieve(url, out_path)
    print(f"Saved to: {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MediaPipe pose model")
    parser.add_argument(
        "--model",
        default="full",
        choices=list(MODELS),
        help="lite=fast, full=balanced (default), heavy=most accurate",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts" / "mediapipe",
    )
    args = parser.parse_args()
    download(args.model, args.out_dir)


if __name__ == "__main__":
    main()
