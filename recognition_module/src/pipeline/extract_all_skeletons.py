"""
Extract per-frame skeleton JSON for all exercises under output/frames/.

Skips barbell_biceps_curl by default.
Skips frames that already have a matching .json (resume-safe).

Usage:
  python scripts/extract_all_skeletons.py
  python scripts/extract_all_skeletons.py --skip barbell_biceps_curl
  python scripts/extract_all_skeletons.py --only bench_press
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_model import download
from extract_frame_skeletons import (
    add_setting_args,
    create_landmarker,
    extraction_settings,
    process_frame,
)
from tqdm import tqdm


def process_exercise(
    frames_exercise_dir: Path,
    skeletons_exercise_dir: Path,
    model_path: Path,
    skip_existing: bool = True,
    running_mode: str = "IMAGE",
    num_poses: int = 2,
    confidence: float = 0.5,
    settings: dict | None = None,
    store_extra_poses: bool = False,
    fps_lookup: dict | None = None,
    progress: bool = True,
) -> dict:
    """Defaults reproduce the v1 extraction. In VIDEO mode a fresh landmarker is
    used per clip, and a partially extracted clip is redone from frame 0."""
    video_dirs = sorted(p for p in frames_exercise_dir.iterdir() if p.is_dir())
    if not video_dirs:
        print(f"[skip] no video folders in {frames_exercise_dir}")
        return {"videos": 0, "frames": 0, "detected": 0, "skipped": 0}

    total_frames = 0
    detected = 0
    skipped = 0
    landmarker = None
    if running_mode == "IMAGE":
        landmarker = create_landmarker(model_path, running_mode, num_poses, confidence)

    try:
        for video_dir in video_dirs:
            frames = sorted(video_dir.glob("frame_*.jpg"))
            if not frames:
                print(f"[skip] no frames in {video_dir.name}")
                continue

            out_dir = skeletons_exercise_dir / video_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            video_detected = 0
            video_skipped = 0

            existing = [out_dir / f"{f.stem}.json" for f in frames]
            existing = [e for e in existing if e.exists()]
            if skip_existing and existing:
                # never mix extraction settings inside one output tree
                old = json.loads(existing[0].read_text(encoding="utf-8")).get("extraction")
                if old != settings:
                    raise RuntimeError(
                        f"{existing[0]} was written with different extraction "
                        f"settings; use a new --skeletons-root or --force"
                    )

            redo_video = running_mode == "VIDEO" and len(existing) < len(frames)
            ts_step = None
            if running_mode == "VIDEO":
                fps = (fps_lookup or {}).get(
                    f"{frames_exercise_dir.name}/{video_dir.name}", 30.0
                )
                ts_step = 1000.0 / fps
                landmarker = create_landmarker(
                    model_path, running_mode, num_poses, confidence
                )

            try:
                for i, frame_path in enumerate(
                    tqdm(frames, desc=video_dir.name, unit="fr", disable=not progress)
                ):
                    out_json = out_dir / f"{frame_path.stem}.json"
                    if skip_existing and out_json.exists() and not redo_video:
                        video_skipped += 1
                        skipped += 1
                        total_frames += 1
                        continue

                    ts = int(round(i * ts_step)) if ts_step else None
                    if process_frame(landmarker, frame_path, out_json, settings, ts,
                                     store_extra_poses):
                        video_detected += 1
                        detected += 1
                    total_frames += 1
            finally:
                if running_mode == "VIDEO":
                    landmarker.close()

            print(
                f"[OK] {video_dir.name}: detected={video_detected}, "
                f"skipped={video_skipped}, total={len(frames)} -> {out_dir}",
                flush=True,
            )
    finally:
        if running_mode == "IMAGE":
            landmarker.close()

    return {
        "videos": len(video_dirs),
        "frames": total_frames,
        "detected": detected,
        "skipped": skipped,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]  # gym-form-coach
    parser = argparse.ArgumentParser(description="Skeleton coords for all exercises")
    parser.add_argument("--frames-root", type=Path, default=root / "data" / "processed" / "frames")
    parser.add_argument("--skeletons-root", type=Path, default=root / "data" / "processed" / "skeletons")
    parser.add_argument("--model-dir", type=Path, default=root / "models")
    parser.add_argument("--model", default="full", choices=["lite", "full", "heavy"])
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        help="Exercise slug to skip (repeatable). Default skips barbell_biceps_curl.",
    )
    parser.add_argument("--only", nargs="+", default=None,
                        help="Only these exercise slugs")
    parser.add_argument(
        "--no-default-skip",
        action="store_true",
        help="Do not auto-skip barbell_biceps_curl",
    )
    parser.add_argument("--force", action="store_true", help="Recompute even if JSON exists")
    add_setting_args(parser)
    parser.add_argument(
        "--video-metadata", type=Path,
        default=root / "data" / "metadata" / "video_metadata.csv",
        help="fps source for VIDEO-mode timestamps (effective_fps column)",
    )
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable per-video progress bars (for log files)")
    args = parser.parse_args()

    skip = set(args.skip)
    if not args.no_default_skip:
        skip.add("barbell_biceps_curl")

    exercises = sorted(p for p in args.frames_root.iterdir() if p.is_dir())
    if args.only:
        missing = set(args.only) - {p.name for p in exercises}
        if missing:
            raise FileNotFoundError(f"Exercise not found under frames: {sorted(missing)}")
        exercises = [p for p in exercises if p.name in args.only]
    exercises = [p for p in exercises if p.name not in skip]

    print(f"Will extract skeletons for {len(exercises)} exercise(s). Skipping: {sorted(skip)}")
    model_path = download(args.model, args.model_dir)
    settings = (
        extraction_settings(model_path, args.running_mode, args.num_poses, args.confidence)
        if args.log_settings else None
    )
    if settings:
        print("Extraction settings:", json.dumps(settings), flush=True)
    fps_lookup = {}
    if args.running_mode == "VIDEO" and args.video_metadata.exists():
        with open(args.video_metadata, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    fps_lookup[f"{r['exercise']}/{r['video_name']}"] = float(r["effective_fps"])
                except (KeyError, ValueError):
                    pass

    for ex_dir in exercises:
        print(f"\n===== {ex_dir.name} =====")
        stats = process_exercise(
            frames_exercise_dir=ex_dir,
            skeletons_exercise_dir=args.skeletons_root / ex_dir.name,
            model_path=model_path,
            skip_existing=not args.force,
            running_mode=args.running_mode,
            num_poses=args.num_poses,
            confidence=args.confidence,
            settings=settings,
            store_extra_poses=args.store_extra_poses,
            fps_lookup=fps_lookup,
            progress=not args.no_progress,
        )
        print(
            f"Done {ex_dir.name}: videos={stats['videos']}, frames={stats['frames']}, "
            f"detected={stats['detected']}, skipped={stats['skipped']}"
        )

    print("\n===== ALL SKELETONS DONE =====")


if __name__ == "__main__":
    main()
