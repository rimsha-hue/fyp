"""
Build a single metadata CSV from extracted frames.

Creates:
  metadata/dataset_metadata.csv

Columns:
  exercise, total_videos, video_name, num_frames, total_frames
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def collect_rows(frames_root: Path) -> list[dict]:
    if not frames_root.is_dir():
        raise FileNotFoundError(f"Frames root not found: {frames_root}")

    per_video: list[dict] = []
    for exercise_dir in sorted(p for p in frames_root.iterdir() if p.is_dir()):
        for video_dir in sorted(p for p in exercise_dir.iterdir() if p.is_dir()):
            num_frames = sum(1 for _ in video_dir.glob("frame_*.jpg"))
            per_video.append(
                {
                    "exercise": exercise_dir.name,
                    "video_name": video_dir.name,
                    "num_frames": num_frames,
                }
            )
    return per_video


def write_metadata_csv(per_video: list[dict], out_csv: Path) -> Path:
    totals_videos: dict[str, int] = defaultdict(int)
    totals_frames: dict[str, int] = defaultdict(int)
    for row in per_video:
        totals_videos[row["exercise"]] += 1
        totals_frames[row["exercise"]] += row["num_frames"]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "exercise",
                "total_videos",
                "video_name",
                "num_frames",
                "total_frames",
            ],
        )
        writer.writeheader()
        for row in per_video:
            ex = row["exercise"]
            writer.writerow(
                {
                    "exercise": ex,
                    "total_videos": totals_videos[ex],
                    "video_name": row["video_name"],
                    "num_frames": row["num_frames"],
                    "total_frames": totals_frames[ex],
                }
            )
    return out_csv


def main() -> None:
    root = Path(__file__).resolve().parents[2]  # gym-form-coach
    parser = argparse.ArgumentParser(description="Create one metadata CSV from frames")
    parser.add_argument("--frames-root", type=Path, default=root / "data" / "processed" / "frames")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=root / "metadata" / "dataset_metadata.csv",
    )
    args = parser.parse_args()

    rows = collect_rows(args.frames_root)
    if not rows:
        raise SystemExit(f"No exercise/video frames found under {args.frames_root}")

    out = write_metadata_csv(rows, args.out_csv)

    # remove old split CSVs if they exist
    for old in (args.out_csv.parent / "video_metadata.csv", args.out_csv.parent / "exercise_summary.csv"):
        if old.exists():
            old.unlink()

    print(f"Wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
