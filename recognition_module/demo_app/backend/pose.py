"""MediaPipe pose with EXACTLY the v2 training extraction settings.

Uses create_landmarker() from src/pipeline/extract_frame_skeletons.py
(heavy model, IMAGE mode, num_poses=2, all confidences 0.5) and keeps pose[0]
- image landmarks for drawing, world landmarks for the model - like the
"pose0" selection in training. IMAGE mode keeps no state between frames, so a
pool of landmarker instances gives the same result as a single one.

Frames are processed in memory only; nothing is written to disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from demo_app.backend.settings import demo_config, repo_path
from src.pipeline.extract_frame_skeletons import create_landmarker


@dataclass
class PoseResult:
    present: bool
    img: np.ndarray | None = None      # (33, 2) normalised x, y in [0, 1] (unmirrored)
    vis: np.ndarray | None = None      # (33,) visibility
    world: np.ndarray | None = None    # (33, 3) world metres, NaN if MediaPipe gave none
    num_poses: int = 0
    width: int = 0
    height: int = 0


def result_to_pose(result, width: int, height: int) -> PoseResult:
    """MediaPipe result -> pose[0], as the extractor stores it (joints = pose[0]
    image landmarks, world_joints = pose_world_landmarks[0])."""
    n = len(result.pose_landmarks) if result.pose_landmarks else 0
    if n == 0:
        return PoseResult(False, num_poses=0, width=width, height=height)
    lms = result.pose_landmarks[0]
    img = np.array([[lm.x, lm.y] for lm in lms], np.float32)
    vis = np.array([lm.visibility for lm in lms], np.float32)
    world = np.full((33, 3), np.nan, np.float32)
    if result.pose_world_landmarks:
        world = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks[0]],
                         np.float32)
    return PoseResult(True, img, vis, world, n, width, height)


class PosePool:
    """Pool of identical IMAGE-mode landmarkers, one per worker thread."""

    def __init__(self, workers: int | None = None):
        c = demo_config()["pose"]
        self.settings = c
        self.model_path = repo_path(c["model"])
        n = workers or int(os.environ.get("COACH_POSE_WORKERS") or c.get("workers", 1))
        self._q: queue.Queue = queue.Queue()
        for _ in range(n):
            self._q.put(create_landmarker(self.model_path, c["running_mode"],
                                          int(c["num_poses"]), float(c["confidence"])))
        self.size = n

    def detect_bgr(self, bgr: np.ndarray) -> PoseResult:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lm = self._q.get()
        try:
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        finally:
            self._q.put(lm)
        return result_to_pose(res, w, h)

    def detect_jpeg(self, data: bytes) -> PoseResult:
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return PoseResult(False)
        return self.detect_bgr(bgr)


def check_against_training(skeletons_root: Path, sample_clip: str) -> dict:
    """Compare the demo's pose settings with the 'extraction' block written into
    the v2 training JSONs. Raises if anything differs. Without local training skeletons, the same
    block is read from demo_app/config/training_extraction.json (a copy of it; settings only)."""
    c = demo_config()["pose"]
    f = next(iter(sorted((skeletons_root / sample_clip).glob("frame_*.json"))), None)
    if f is None:
        f = repo_path("demo_app/config/training_extraction.json")
        if not f.exists():
            raise RuntimeError(f"no frame JSON in {skeletons_root / sample_clip} and no {f}")
        ex = json.loads(f.read_text(encoding="utf-8"))
    else:
        ex = json.loads(f.read_text(encoding="utf-8")).get("extraction")
    if not ex:
        raise RuntimeError(f"{f} has no 'extraction' block")
    model = repo_path(c["model"])
    mine = {"model": model.stem,
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "running_mode": c["running_mode"], "num_poses": int(c["num_poses"]),
            "min_pose_detection_confidence": float(c["confidence"]),
            "min_pose_presence_confidence": float(c["confidence"]),
            "min_tracking_confidence": float(c["confidence"])}
    diff = {k: (v, ex.get(k)) for k, v in mine.items() if ex.get(k) != v}
    if diff:
        raise RuntimeError(f"pose settings differ from training extraction: {diff}")
    return {**mine, "mediapipe_demo": mp.__version__,
            "mediapipe_training": ex.get("mediapipe_version")}
