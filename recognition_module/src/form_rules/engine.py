from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from src.research.skeleton_layout import MP


RULES_PATH = Path(__file__).with_name("rules.yaml")
MIN_VISIBILITY = 0.5


def strict() -> bool:
    """COACH_FORM_STRICT=1: checks tested on too few people are only logged."""
    return os.environ.get("COACH_FORM_STRICT", "").strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=2)
def _read_rules(only_passed: bool) -> dict:
    doc = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    if only_passed:
        for checks in doc["exercise"].values():
            for c in checks.values():
                if c.get("status") == "trial":
                    c["status"] = "logged"
    return doc


def _load_rules() -> dict:
    return _read_rules(strict())


class FormRuleEngine:
    def __init__(self, rules: dict | None = None):
        doc = rules if rules is not None else _load_rules()
        self.rules = doc["exercise"]

    @staticmethod
    def midpoint(world: np.ndarray, left: str, right: str) -> np.ndarray:
        return (world[MP[left]] + world[MP[right]]) / 2

    @staticmethod
    def angle(world: np.ndarray, vis: np.ndarray, a: str, b: str, c: str) -> float | None:
        indices = (MP[a], MP[b], MP[c])
        if np.any(vis[list(indices)] < MIN_VISIBILITY):
            return None
        u = world[indices[0]] - world[indices[1]]
        v = world[indices[2]] - world[indices[1]]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-6 or nv < 1e-6:
            return None
        cosine = np.dot(u, v) / (nu * nv)
        if not math.isfinite(float(cosine)):
            return None
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    @staticmethod
    def trunk_lean(world: np.ndarray, vis: np.ndarray) -> float | None:
        shoulders = (world[MP["left_shoulder"]] + world[MP["right_shoulder"]]) / 2
        hips = (world[MP["left_hip"]] + world[MP["right_hip"]] ) / 2
        if min(vis[MP["left_shoulder"]], vis[MP["right_shoulder"]],
               vis[MP["left_hip"]], vis[MP["right_hip"]]) < MIN_VISIBILITY:
            return None
        trunk = shoulders - hips
        norm = np.linalg.norm(trunk)
        if norm < 1e-6:
            return None
        vertical = np.array([0.0, -1.0, 0.0])
        cosine = np.dot(trunk, vertical) / norm
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    @staticmethod
    def torso_ratio(img: np.ndarray | None, vis: np.ndarray) -> float | None:
        """Image torso length / image shoulder width. A forward or backward lean foreshortens the torso, which is how a
        swing is seen from the front (depth is not measured well there)."""
        ids = [MP[n] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
        if img is None or np.any(vis[ids] < MIN_VISIBILITY):
            return None
        sh = (img[ids[0]] + img[ids[1]]) / 2
        hip = (img[ids[2]] + img[ids[3]]) / 2
        width = np.linalg.norm(img[ids[0]] - img[ids[1]])
        return None if width < 1e-6 else float(np.linalg.norm(sh - hip) / width)

    @staticmethod
    def swing_equivalent(values) -> float | None:
        """Torso-length series -> equivalent lean range in degrees: arccos(min/max)."""
        v = [x for x in values if x is not None and math.isfinite(x) and x > 0]
        if len(v) < 3:
            return None
        return float(np.degrees(np.arccos(np.clip(min(v) / max(v), 0.0, 1.0))))

    @staticmethod
    def knee_past_toe(world: np.ndarray, vis: np.ndarray, side: str) -> float | None:
        """How far the knee is ahead of the toe (horizontal, along the foot), as a share of shin length."""
        ids = [MP[f"{side}_{n}"] for n in ("knee", "ankle", "foot_index")]
        if np.any(vis[ids] < MIN_VISIBILITY):
            return None
        knee, ankle, toe = world[ids[0]], world[ids[1]], world[ids[2]]
        flat = np.array([1.0, 0.0, 1.0])
        foot, kv = (toe - ankle) * flat, (knee - ankle) * flat
        nf, shin = np.linalg.norm(foot), np.linalg.norm(knee - ankle)
        if nf < 1e-6 or shin < 1e-6:
            return None
        return float((np.dot(kv, foot / nf) - nf) / shin)

    @staticmethod
    def stance_ratio(world: np.ndarray, vis: np.ndarray) -> float | None:
        """Foot-to-foot distance / shoulder width (horizontal)."""
        ids = [MP[n] for n in ("left_foot_index", "right_foot_index", "left_shoulder", "right_shoulder")]
        if np.any(vis[ids] < MIN_VISIBILITY):
            return None
        flat = np.array([1.0, 0.0, 1.0])
        feet = np.linalg.norm((world[ids[0]] - world[ids[1]]) * flat)
        shoulders = np.linalg.norm((world[ids[2]] - world[ids[3]]) * flat)
        return None if shoulders < 1e-6 else float(feet / shoulders)

    @staticmethod
    def elbow_flare(world: np.ndarray, vis: np.ndarray, side: str) -> float | None:
        """Angle between upper arm and torso (shoulder->hip): ~45 deg tucked, ~90 deg flared."""
        return FormRuleEngine.angle(world, vis, f"{side}_elbow", f"{side}_shoulder", f"{side}_hip")

    @staticmethod
    def valid_world_frame(frame: Mapping) -> bool:
        return bool(frame.get("present", True)) and frame.get("world") is not None

    @staticmethod
    def rep_frames(frames: list[Mapping], start_t: float | None,
                   end_t: float | None) -> list[Mapping]:
        if start_t is None and end_t is None:
            return frames
        return [
            frame for frame in frames
            if (start_t is None or float(frame["t"]) >= start_t)
            and (end_t is None or float(frame["t"]) <= end_t)
        ]

    def evaluate_rep(self, exercise: str, frames: list[Mapping],
                     start_t: float | None = None, peak_t: float | None = None,
                     end_t: float | None = None, recognition_status: str = "ok",
                     recognition_confidence: float = 1.0) -> list[tuple[str, str, float | None]]:
        """[(check, pass | fail | not_assessable, value)] of one rep, graded exactly as in the set report (curl.CurlSet)."""
        from src.form_rules.curl import COL, frame_row, near_side      # curl.py imports this module
        from src.form_rules.grade import LEGS, grade
        if exercise not in self.rules:
            return []
        rules = self.rules[exercise]
        window = self.rep_frames(frames, start_t, end_t)
        if recognition_status != "ok" or recognition_confidence < 0.7 or not window:
            return [(k, "not_assessable", None) for k in rules]
        a = np.array([frame_row(float(f["t"]), self.valid_world_frame(f), f.get("world"), f.get("vis"), f.get("img"),
                                f.get("aspect")) for f in window], float)
        g = grade(exercise, a, near_side(a, legs=exercise in LEGS), COL, rules)
        return [(k, c["status"], c["value"]) for k, c in g["checks"].items()]

    @staticmethod
    def _knee_ankle_ratio(world: np.ndarray, vis: np.ndarray,
                          img: np.ndarray | None) -> float | None:
        if min(vis[MP["left_knee"]], vis[MP["right_knee"]],
               vis[MP["left_ankle"]], vis[MP["right_ankle"]]) < MIN_VISIBILITY:
            return None
        if img is None:
            left_knee, right_knee = world[MP["left_knee"]], world[MP["right_knee"]]
            left_ankle, right_ankle = world[MP["left_ankle"]], world[MP["right_ankle"]]
            knee = np.linalg.norm(left_knee[:2] - right_knee[:2])
            ankle = np.linalg.norm(left_ankle[:2] - right_ankle[:2])
        else:
            left_knee, right_knee = img[MP["left_knee"]], img[MP["right_knee"]]
            left_ankle, right_ankle = img[MP["left_ankle"]], img[MP["right_ankle"]]
            knee = np.linalg.norm(left_knee - right_knee)
            ankle = np.linalg.norm(left_ankle - right_ankle)
        if ankle < 1e-6:
            return None
        return float(knee / ankle)
