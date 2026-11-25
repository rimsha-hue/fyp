"""Extract frames from gym exercise videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def list_videos(videos_dir: Path) -> list[Path]:
    """Videos directly under videos_dir, or recursively in exercise subfolders."""
    videos = sorted(
        p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        videos = sorted(
            p
            for p in videos_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
    if not videos:
        raise FileNotFoundError(
            f"No videos found in {videos_dir} (checked top level and subfolders). "
            "Put .mp4/.mov files there first."
        )
    return videos


def extract_frames(
    video_path: Path,
    out_dir: Path,
    every_n: int = 1,
    max_frames: int | None = None,
    resize_width: int | None = None,
) -> dict:
    """
    Save frames as JPG images.

    every_n: keep 1 frame every N frames (1 = all frames)
    max_frames: stop after this many saved frames
    resize_width: optional width resize (height keeps aspect ratio)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    idx = 0
    pbar = tqdm(total=total if total > 0 else None, desc=video_path.name, unit="fr")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if idx % every_n == 0:
            if resize_width and frame.shape[1] != resize_width:
                scale = resize_width / frame.shape[1]
                new_h = int(frame.shape[0] * scale)
                frame = cv2.resize(frame, (resize_width, new_h), interpolation=cv2.INTER_AREA)

            name = f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
            if max_frames is not None and saved >= max_frames:
                idx += 1
                pbar.update(1)
                break

        idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    return {
        "video": str(video_path),
        "frames_dir": str(out_dir),
        "fps": fps,
        "total_video_frames": idx,
        "saved_frames": saved,
        "every_n": every_n,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]  # gym-form-coach
    parser = argparse.ArgumentParser(description="Extract frames from gym videos")
    parser.add_argument("--videos-dir", type=Path, default=root / "data" / "raw" / "videos")
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "processed" / "frames")
    parser.add_argument("--every-n", type=int, default=1, help="Save 1 of every N frames")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--resize-width", type=int, default=None)
    parser.add_argument("--video", type=str, default=None, help="Process only this filename")
    args = parser.parse_args()

    videos = list_videos(args.videos_dir)
    if args.video:
        videos = [p for p in videos if p.name == args.video]
        if not videos:
            raise FileNotFoundError(f"Video not found: {args.video}")

    for video in videos:
        stem = video.stem
        info = extract_frames(
            video_path=video,
            out_dir=args.out_dir / stem,
            every_n=max(1, args.every_n),
            max_frames=args.max_frames,
            resize_width=args.resize_width,
        )
        print(
            f"[OK] {stem}: saved {info['saved_frames']} frames "
            f"(video fps={info['fps']:.2f}) -> {info['frames_dir']}"
        )


if __name__ == "__main__":
    main()
