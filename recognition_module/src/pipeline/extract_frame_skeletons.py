"""
Extract per-frame skeleton coordinates from already-saved JPG frames.

Output layout:
  output/skeletons/<exercise>/<video_name>/frame_000000.json
  output/skeletons/<exercise>/<video_name>/frame_000001.json
  ...

Each JSON filename matches its frame (frame_000000.jpg -> frame_000000.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_model import download

LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


RUNNING_MODES = ("IMAGE", "VIDEO")


def create_landmarker(
    model_path: Path,
    running_mode: str = "IMAGE",
    num_poses: int = 2,
    confidence: float = 0.5,
) -> vision.PoseLandmarker:
    """Defaults reproduce the v1 extraction (IMAGE, num_poses=2, all 0.5)."""
    if running_mode not in RUNNING_MODES:
        raise ValueError(f"running_mode must be one of {RUNNING_MODES}")
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=getattr(vision.RunningMode, running_mode),
        num_poses=num_poses,
        min_pose_detection_confidence=confidence,
        min_pose_presence_confidence=confidence,
        min_tracking_confidence=confidence,
    )
    return vision.PoseLandmarker.create_from_options(options)


def extraction_settings(
    model_path: Path, running_mode: str, num_poses: int, confidence: float
) -> dict:
    """Settings written into every frame JSON when they are logged."""
    h = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    try:
        git_hash = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True,
        ).stdout.strip()
    except OSError:
        git_hash = ""
    return {
        "model": Path(model_path).stem,
        "model_sha256": h,
        "running_mode": running_mode,
        "num_poses": num_poses,
        "min_pose_detection_confidence": confidence,
        "min_pose_presence_confidence": confidence,
        "min_tracking_confidence": confidence,
        "primary_pose": "index 0 of MediaPipe output",
        "mediapipe_version": mp.__version__,
        "git_hash": git_hash,
    }


def landmarks_bbox(pose_landmarks) -> dict:
    """Bounding box of all 33 image landmarks (normalized, unclipped)."""
    xs = [float(lm.x) for lm in pose_landmarks]
    ys = [float(lm.y) for lm in pose_landmarks]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return {"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1,
            "area": (x1 - x0) * (y1 - y0)}


def landmarks_to_dict(pose_landmarks) -> dict:
    joints = {}
    for name, lm in zip(LANDMARK_NAMES, pose_landmarks):
        joints[name] = {
            "x": float(lm.x),
            "y": float(lm.y),
            "z": float(lm.z),
            "visibility": float(lm.visibility),
        }
    return joints


def world_landmarks_to_dict(world_landmarks) -> dict:
    joints = {}
    for name, lm in zip(LANDMARK_NAMES, world_landmarks):
        joints[name] = {
            "x": float(lm.x),
            "y": float(lm.y),
            "z": float(lm.z),
            "visibility": float(getattr(lm, "visibility", 0.0)),
        }
    return joints


def process_frame(
    landmarker: vision.PoseLandmarker,
    frame_path: Path,
    out_json: Path,
    settings: dict | None = None,
    timestamp_ms: int | None = None,
    store_extra_poses: bool = False,
) -> bool:
    """Write one frame JSON. With settings=None, store_extra_poses=False and
    IMAGE mode (timestamp_ms=None) the output is identical to v1."""
    frame_bgr = cv2.imread(str(frame_path))
    if frame_bgr is None:
        payload = {
            "frame": frame_path.name,
            "width": 0,
            "height": 0,
            "has_pose": False,
            "num_poses_detected": 0,
            "error": "unreadable",
            "coord_note": {
                "image_landmarks": "x,y normalized to [0,1]; z is relative depth",
                "world_landmarks": "x,y,z in meters, origin near hips (if available)",
            },
            "joints": {},
            "world_joints": {},
        }
        if settings is not None:
            payload["extraction"] = settings
        if store_extra_poses:
            payload["primary_bbox"] = None
            payload["other_poses"] = []
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return False

    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    if timestamp_ms is None:
        result = landmarker.detect(mp_image)
    else:
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

    num_poses_detected = len(result.pose_landmarks) if result.pose_landmarks else 0
    has_pose = num_poses_detected > 0
    payload = {
        "frame": frame_path.name,
        "width": w,
        "height": h,
        "has_pose": has_pose,
        "num_poses_detected": num_poses_detected,
        "coord_note": {
            "image_landmarks": "x,y normalized to [0,1]; z is relative depth",
            "world_landmarks": "x,y,z in meters, origin near hips (if available)",
        },
        "joints": {},
        "world_joints": {},
    }

    if settings is not None:
        payload["extraction"] = settings

    if has_pose:
        payload["joints"] = landmarks_to_dict(result.pose_landmarks[0])
        if result.pose_world_landmarks:
            payload["world_joints"] = world_landmarks_to_dict(result.pose_world_landmarks[0])

    if store_extra_poses:
        # pose[0] stays the primary pose; further poses are kept so that person
        # selection can be done explicitly later (see results/detect_test).
        payload["primary_bbox"] = (
            landmarks_bbox(result.pose_landmarks[0]) if has_pose else None
        )
        payload["other_poses"] = [
            {
                "pose_index": k,
                "bbox": landmarks_bbox(result.pose_landmarks[k]),
                "joints": landmarks_to_dict(result.pose_landmarks[k]),
                "world_joints": (
                    world_landmarks_to_dict(result.pose_world_landmarks[k])
                    if result.pose_world_landmarks
                    and k < len(result.pose_world_landmarks)
                    else {}
                ),
            }
            for k in range(1, num_poses_detected)
        ]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return has_pose


def process_exercise(
    frames_exercise_dir: Path,
    skeletons_exercise_dir: Path,
    model_path: Path,
    video_name: str | None = None,
    running_mode: str = "IMAGE",
    num_poses: int = 2,
    confidence: float = 0.5,
    fps: float = 30.0,
    log_settings: bool = False,
    store_extra_poses: bool = False,
) -> None:
    if not frames_exercise_dir.is_dir():
        raise FileNotFoundError(f"Frames dir not found: {frames_exercise_dir}")

    video_dirs = sorted(p for p in frames_exercise_dir.iterdir() if p.is_dir())
    if video_name:
        video_dirs = [p for p in video_dirs if p.name == video_name]
        if not video_dirs:
            raise FileNotFoundError(f"Video folder not found: {video_name}")

    if not video_dirs:
        raise FileNotFoundError(f"No video folders inside: {frames_exercise_dir}")

    settings = (
        extraction_settings(model_path, running_mode, num_poses, confidence)
        if log_settings else None
    )
    for video_dir in video_dirs:
        frames = sorted(video_dir.glob("frame_*.jpg"))
        if not frames:
            print(f"[skip] no frames in {video_dir}")
            continue

        out_dir = skeletons_exercise_dir / video_dir.name
        detected = 0
        # fresh landmarker per video (VIDEO-mode timestamps restart per clip)
        landmarker = create_landmarker(model_path, running_mode, num_poses, confidence)
        try:
            for i, frame_path in enumerate(tqdm(frames, desc=video_dir.name, unit="fr")):
                out_json = out_dir / f"{frame_path.stem}.json"
                ts = int(round(i * 1000.0 / fps)) if running_mode == "VIDEO" else None
                if process_frame(landmarker, frame_path, out_json, settings, ts,
                                 store_extra_poses):
                    detected += 1
        finally:
            landmarker.close()

        print(
            f"[OK] {video_dir.name}: {detected}/{len(frames)} poses -> {out_dir}"
        )


def add_setting_args(parser: argparse.ArgumentParser) -> None:
    """Extraction-setting CLI arguments (defaults = v1 extraction)."""
    parser.add_argument("--running-mode", default="IMAGE", choices=RUNNING_MODES)
    parser.add_argument("--num-poses", type=int, default=2)
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="min detection / presence / tracking confidence (all set to this value)",
    )
    parser.add_argument(
        "--log-settings", action="store_true",
        help="Write an 'extraction' block with all settings into every frame JSON",
    )
    parser.add_argument(
        "--store-extra-poses", action="store_true",
        help="Also store poses other than pose[0] ('other_poses') and bboxes",
    )


def main() -> None:
    root = Path(__file__).resolve().parents[2]  # gym-form-coach
    parser = argparse.ArgumentParser(
        description="Per-frame skeleton JSON: skeletons/<exercise>/<video>/frame_XXXXXX.json"
    )
    parser.add_argument(
        "--exercise",
        required=True,
        help="Exercise folder name, e.g. barbell_biceps_curl",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=root / "data" / "processed" / "frames",
        help="Root frames dir (contains <exercise>/<video>/frame_*.jpg)",
    )
    parser.add_argument(
        "--skeletons-root",
        type=Path,
        default=root / "data" / "processed" / "skeletons",
        help="Root skeletons dir (will create <exercise>/<video>/frame_*.json)",
    )
    parser.add_argument("--model-dir", type=Path, default=root / "models")
    parser.add_argument("--model", default="full", choices=["lite", "full", "heavy"])
    parser.add_argument("--video", type=str, default=None, help="Only one video folder name")
    add_setting_args(parser)
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Frame rate for VIDEO-mode timestamps")
    args = parser.parse_args()

    model_path = download(args.model, args.model_dir)
    process_exercise(
        frames_exercise_dir=args.frames_root / args.exercise,
        skeletons_exercise_dir=args.skeletons_root / args.exercise,
        model_path=model_path,
        video_name=args.video,
        running_mode=args.running_mode,
        num_poses=args.num_poses,
        confidence=args.confidence,
        fps=args.fps,
        log_settings=args.log_settings,
        store_extra_poses=args.store_extra_poses,
    )


if __name__ == "__main__":
    main()
