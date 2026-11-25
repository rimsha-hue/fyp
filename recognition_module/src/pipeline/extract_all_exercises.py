"""
Extract frames for all exercises under Dataset/, one exercise at a time.

Skips already-done exercises by default (barbell biceps curl).
After each exercise, rebuilds metadata/dataset_metadata.csv.

Usage:
  python scripts/extract_all_exercises.py
  python scripts/extract_all_exercises.py --skip "barbell biceps curl"
  python scripts/extract_all_exercises.py --only "bench press"
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_metadata import collect_rows, write_metadata_csv
from extract_frames import VIDEO_EXTS, extract_frames


def exercise_slug(name: str) -> str:
    """'bench press' / 'push-up' / 'pull Up' -> bench_press / push_up / pull_up"""
    s = name.strip().lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def list_exercise_dirs(dataset_dir: Path) -> list[Path]:
    return sorted(p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def list_videos_in(exercise_dir: Path) -> list[Path]:
    return sorted(
        p for p in exercise_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def process_exercise(
    exercise_dir: Path,
    frames_root: Path,
    every_n: int = 1,
    skip_existing: bool = True,
) -> dict:
    slug = exercise_slug(exercise_dir.name)
    videos = list_videos_in(exercise_dir)
    if not videos:
        print(f"[skip] no videos in {exercise_dir.name}")
        return {"exercise": slug, "videos": 0, "frames": 0, "failed": 0, "skipped": 0}

    out_exercise = frames_root / slug
    total_frames = 0
    failed = 0
    skipped = 0
    print(f"\n===== {exercise_dir.name}  ->  {slug}  ({len(videos)} videos) =====")

    for i, video in enumerate(videos, 1):
        out_dir = out_exercise / video.stem
        if skip_existing and out_dir.is_dir() and any(out_dir.glob("frame_*.jpg")):
            n = sum(1 for _ in out_dir.glob("frame_*.jpg"))
            total_frames += n
            skipped += 1
            print(f"  [{i}/{len(videos)}] {video.name}: already has {n} frames (skip)")
            continue

        try:
            info = extract_frames(
                video_path=video,
                out_dir=out_dir,
                every_n=every_n,
            )
        except Exception as exc:  # noqa: BLE001 - keep batch running on bad files
            failed += 1
            print(f"  [{i}/{len(videos)}] {video.name}: FAILED ({exc})")
            continue

        total_frames += info["saved_frames"]
        print(
            f"  [{i}/{len(videos)}] {video.name}: "
            f"{info['saved_frames']} frames -> {out_dir}"
        )

    return {
        "exercise": slug,
        "videos": len(videos),
        "frames": total_frames,
        "failed": failed,
        "skipped": skipped,
    }


def rebuild_metadata(frames_root: Path, metadata_csv: Path) -> None:
    rows = collect_rows(frames_root)
    if not rows:
        print("[warn] no frames yet; metadata not written")
        return
    write_metadata_csv(rows, metadata_csv)
    print(f"[metadata] updated {metadata_csv} ({len(rows)} videos)")


def main() -> None:
    root = Path(__file__).resolve().parents[2]  # gym-form-coach
    parser = argparse.ArgumentParser(description="Extract frames for all Dataset exercises")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=root.parent / "Dataset",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=root / "data" / "processed" / "frames",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=root / "metadata" / "dataset_metadata.csv",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        help="Exercise folder name to skip (can repeat). Default skips barbell biceps curl.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Process only this exercise folder name",
    )
    parser.add_argument("--every-n", type=int, default=1)
    parser.add_argument(
        "--no-default-skip",
        action="store_true",
        help="Do not auto-skip 'barbell biceps curl'",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract even if frames already exist",
    )
    args = parser.parse_args()

    skip = set(args.skip)
    if not args.no_default_skip:
        skip.add("barbell biceps curl")

    if not args.dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset not found: {args.dataset_dir}")

    exercises = list_exercise_dirs(args.dataset_dir)
    if args.only:
        exercises = [p for p in exercises if p.name == args.only]
        if not exercises:
            raise FileNotFoundError(f"Exercise not found: {args.only}")

    exercises = [p for p in exercises if p.name not in skip]
    print(f"Will process {len(exercises)} exercise(s). Skipping: {sorted(skip) or 'none'}")

    results = []
    for ex in exercises:
        result = process_exercise(
            ex,
            args.frames_root,
            every_n=max(1, args.every_n),
            skip_existing=not args.force,
        )
        results.append(result)
        # update CSV after each exercise so progress is saved
        rebuild_metadata(args.frames_root, args.metadata_csv)

    print("\n===== DONE =====")
    for r in results:
        print(
            f"  {r['exercise']}: {r['videos']} videos, {r['frames']} frames "
            f"(skipped={r.get('skipped', 0)}, failed={r.get('failed', 0)})"
        )


if __name__ == "__main__":
    main()
