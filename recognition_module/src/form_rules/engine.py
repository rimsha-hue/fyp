from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import yaml

from src.research.skeleton_layout import MP


RULES_PATH = Path(__file__).with_name("rules.yaml")
MIN_VISIBILITY = 0.5
MAX_VISIBILITY_BAD_SHARE = 0.20
MIN_MOVEMENT_DEG = 20.0


def _load_rules() -> dict:
    return yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))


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
    def view(img: np.ndarray, vis: np.ndarray) -> str:
        left, right = MP["left_shoulder"], MP["right_shoulder"]
        if vis[left] < MIN_VISIBILITY or vis[right] < MIN_VISIBILITY:
            return "not_assessable"
        span = abs(float(img[left, 0]) - float(img[right, 0]))
        if span >= 0.15:
            return "front"
        if span <= 0.04:
            return "side"
        if span < 0.15:
            return "diagonal"

    @staticmethod
    def valid_world_frame(frame: Mapping) -> bool:
        return bool(frame.get("present", True)) and frame.get("world") is not None

    @classmethod
    def median_three(cls, frames: Iterable[Mapping], index: int,
                     joints: tuple[str, ...], measure) -> float | None:
        values = []
        used = 0
        bad = 0
        for frame in list(frames)[max(0, index - 1):index + 2]:
            used += 1
            if not cls.valid_world_frame(frame):
                bad += 1
                continue
            world = np.asarray(frame["world"], dtype=float)
            vis = np.asarray(frame.get("vis"), dtype=float)
            if vis.shape[0] != 33:
                bad += 1
                continue
            if any(vis[MP[joint]] < MIN_VISIBILITY for joint in joints):
                bad += 1
                continue
            img = frame.get("img")
            if img is not None:
                img = np.asarray(img, dtype=float)
            try:
                value = measure(world, vis, img)
            except TypeError:
                value = measure(world, vis)
            if value is not None and math.isfinite(float(value)):
                values.append(float(value))
        if not values or used == 0 or bad / used > MAX_VISIBILITY_BAD_SHARE:
            return None
        return float(np.median(values))

    @staticmethod
    def nearest_side(frames: list[Mapping], kind: str) -> str:
        left_scores, right_scores = [], []
        names = {
            "arm": ("shoulder", "elbow", "wrist"),
            "leg": ("hip", "knee", "ankle"),
        }[kind]
        for frame in frames:
            if not FormRuleEngine.valid_world_frame(frame):
                continue
            world = np.asarray(frame["world"], dtype=float)
            vis = np.asarray(frame.get("vis", np.zeros(33)), dtype=float)
            for side, scores in (("left", left_scores), ("right", right_scores)):
                zs = [
                    float(world[MP[f"{side}_{name}"], 2])
                    for name in names
                    if vis[MP[f"{side}_{name}"]] >= MIN_VISIBILITY
                ]
                if zs:
                    scores.append(float(np.mean(zs)))
        if not left_scores and not right_scores:
            return "left"
        left = float(np.median(left_scores)) if left_scores else 1e9
        right = float(np.median(right_scores)) if right_scores else 1e9
        return "left" if left <= right else "right"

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

    def estimate_view(self, frames: list[Mapping]) -> str:
        views = []
        for frame in frames:
            if not self.valid_world_frame(frame):
                continue
            img = frame.get("img")
            vis = frame.get("vis")
            if img is None or vis is None:
                continue
            view = self.view(np.asarray(img, dtype=float), np.asarray(vis, dtype=float))
            if view != "not_assessable":
                views.append(view)
        if not views:
            return "not_assessable"
        return max(set(views), key=views.count)

    def _movement(self, frames: list[Mapping], exercise: str, side: str) -> float | None:
        values = []
        bad = 0
        used = 0
        for frame in frames:
            used += 1
            if not self.valid_world_frame(frame):
                bad += 1
                continue
            world = np.asarray(frame["world"], dtype=float)
            vis = np.asarray(frame.get("vis", np.zeros(33)), dtype=float)
            if exercise == "barbell_biceps_curl" or exercise == "push_up":
                names = ("shoulder", "elbow", "wrist")
                value = self.angle(world, vis,
                                   f"{side}_{names[0]}", f"{side}_{names[1]}",
                                   f"{side}_{names[2]}")
            else:
                value = self.angle(world, vis,
                                   f"{side}_hip", f"{side}_knee", f"{side}_ankle")
            if value is None:
                bad += 1
            else:
                values.append(value)
        if not values or used == 0 or bad / used > MAX_VISIBILITY_BAD_SHARE:
            return None
        movement = max(values) - min(values)
        return movement if movement >= MIN_MOVEMENT_DEG else None

    def evaluate_rep(self, exercise: str, frames: list[Mapping],
                     start_t: float | None = None, peak_t: float | None = None,
                     end_t: float | None = None, recognition_status: str = "ok",
                     recognition_confidence: float = 1.0) -> list[tuple[str, str, float | None]]:
        if exercise not in self.rules:
            return []
        if recognition_status not in ("ok",) or recognition_confidence < 0.7:
            status = "not_assessable"
        else:
            status = None

        window = self.rep_frames(frames, start_t, end_t)
        if not window:
            status = "not_assessable"
        view = self.estimate_view(window)

        if exercise == "barbell_biceps_curl":
            return self._curl(window, view, status)
        if exercise == "push_up":
            return self._pushup(window, view, status)
        if exercise == "squat":
            return self._squat(window, view, status)
        return []

    def _result(self, check: str, result: str, value: float | None,
                threshold) -> tuple[str, str, float | None]:
        if result == "not_assessable":
            value = None
        return check, result, value

    def _curl(self, frames: list[Mapping], view: str,
              forced_status: str | None) -> list[tuple[str, str, float | None]]:
        cfg = self.rules["barbell_biceps_curl"]
        side = self.nearest_side(frames, "arm")
        movement = self._movement(frames, "barbell_biceps_curl", side)
        assessable = forced_status is None and view in ("side", "diagonal", "front") and movement is not None

        elbow_values = []
        bc1_values = []
        lean_values = []
        torso_values = []
        top_value = None
        bottom_value = None
        if assessable:
            for frame in frames:
                if not self.valid_world_frame(frame):
                    continue
                world = np.asarray(frame["world"], dtype=float)
                vis = np.asarray(frame.get("vis", np.zeros(33)), dtype=float)
                angle = self.angle(world, vis,
                                   f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
                if angle is not None:
                    elbow_values.append(angle)
                if (vis[MP[f"{side}_shoulder"]] >= MIN_VISIBILITY
                        and vis[MP[f"{side}_elbow"]] >= MIN_VISIBILITY
                        and vis[MP[f"{side}_hip"]] >= MIN_VISIBILITY):
                    upper_arm = world[MP[f"{side}_elbow"]] - world[MP[f"{side}_shoulder"]]
                    trunk = world[MP[f"{side}_hip"]] - world[MP[f"{side}_shoulder"]]
                    nu, nv = np.linalg.norm(upper_arm), np.linalg.norm(trunk)
                    if nu >= 1e-6 and nv >= 1e-6:
                        cosine = np.dot(upper_arm, trunk) / (nu * nv)
                        upper_angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
                        if math.isfinite(upper_angle):
                            bc1_values.append(upper_angle)
                lean = self.trunk_lean(world, vis)
                if lean is not None:
                    lean_values.append(lean)
                if view == "front" and frame.get("img") is not None:
                    torso_values.append(self.torso_ratio(np.asarray(frame["img"], dtype=float), vis))

            if elbow_values:
                bottom_value = float(max(elbow_values))
                top_index = int(np.argmin(elbow_values))
                top_value = float(elbow_values[top_index])

            bc2 = max(lean_values) - min(lean_values) if lean_values else None
            bc2_limit = cfg["BC2"]["threshold"]
            if view == "front":                 # swing is a depth movement there: use the torso foreshortening instead
                front = self.swing_equivalent(torso_values)
                if front is not None:
                    bc2, bc2_limit = front, cfg["BC2"]["threshold_front"]
        else:
            bc2, bc2_limit = None, cfg["BC2"]["threshold"]

        bc1 = float(np.percentile(bc1_values, 90)) if bc1_values else None     # not the max: one jittery frame must not fail a rep
        if bc1 is None:
            bc1_result = "not_assessable"
        else:
            bc1_result = "fail" if bc1 > cfg["BC1"]["threshold"] else "pass"
        if bc2 is None:
            bc2_result = "not_assessable"
        else:
            bc2_result = "fail" if bc2 > bc2_limit else "pass"
        bc3_result = ("not_assessable" if top_value is None
                      else "fail" if top_value > cfg["BC3"]["threshold_top"] else "pass")
        bc4_result = ("not_assessable" if bottom_value is None
                      else "fail" if bottom_value < cfg["BC4"]["threshold"] else "pass")

        return [
            self._result("BC1", bc1_result if assessable else "not_assessable", bc1,
                         cfg["BC1"]["threshold"]),
            self._result("BC2", bc2_result if assessable else "not_assessable", bc2,
                         cfg["BC2"]["threshold"]),
            self._result("BC3", bc3_result if assessable else "not_assessable", top_value,
                         cfg["BC3"]["threshold_top"]),
            self._result("BC4", bc4_result if assessable else "not_assessable", bottom_value,
                         cfg["BC4"]["threshold"]),
        ]

    def _pushup(self, frames: list[Mapping], view: str,
                forced_status: str | None) -> list[tuple[str, str, float | None]]:
        cfg = self.rules["push_up"]
        side = self.nearest_side(frames, "arm")
        movement = self._movement(frames, "push_up", side)
        common = forced_status is None and movement is not None

        pu1 = None
        if common and view == "side":
            values = []
            for frame in frames:
                if not self.valid_world_frame(frame):
                    continue
                world = np.asarray(frame["world"], dtype=float)
                vis = np.asarray(frame.get("vis", np.zeros(33)), dtype=float)
                shoulder = (world[MP["left_shoulder"]] + world[MP["right_shoulder"]]) / 2
                hip = (world[MP["left_hip"]] + world[MP["right_hip"]]) / 2
                ankle = world[MP[f"{side}_ankle"]]
                required_vis = (
                    vis[MP["left_shoulder"]],
                    vis[MP["right_shoulder"]],
                    vis[MP["left_hip"]],
                    vis[MP["right_hip"]],
                    vis[MP[f"{side}_ankle"]],
                )
                if min(required_vis) < MIN_VISIBILITY:
                    continue
                u, v = shoulder - hip, ankle - hip
                nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                if nu < 1e-6 or nv < 1e-6:
                    continue
                cosine = np.dot(u, v) / (nu * nv)
                value = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
                if math.isfinite(value):
                    values.append(value)
            pu1 = float(np.percentile(values, 10)) if values else None     # not the minimum: one jittery frame must not fail a rep

        pu2 = None
        elbow_values, elbow_frames = [], []
        if common:
            for frame in frames:
                if not self.valid_world_frame(frame):
                    continue
                world = np.asarray(frame["world"], dtype=float)
                vis = np.asarray(frame.get("vis", np.zeros(33)), dtype=float)
                value = self.angle(world, vis,
                                   f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
                if value is not None:
                    elbow_values.append(value)
                    elbow_frames.append(frame)
            pu2 = min(elbow_values) if elbow_values and view in ("side", "diagonal") else None

        pu3 = None
        if common and elbow_values:
            bottom = int(np.argmin(elbow_values))
            pu3 = self.median_three(
                elbow_frames, bottom,
                (f"{side}_shoulder", f"{side}_elbow", f"{side}_hip"),
                lambda world, vis: self.elbow_flare(world, vis, side))
        pu3_result = ("fail" if pu3 is not None and pu3 > cfg["PU3"]["threshold"]
                      else "pass" if pu3 is not None else "not_assessable")
        pu1_result = ("fail" if pu1 is not None and pu1 < cfg["PU1"]["threshold"]
                      else "pass" if pu1 is not None else "not_assessable")
        pu2_result = ("fail" if pu2 is not None and pu2 > cfg["PU2"]["threshold"]
                      else "pass" if pu2 is not None else "not_assessable")
        return [
            self._result("PU1", pu1_result, pu1, cfg["PU1"]["threshold"]),
            self._result("PU2", pu2_result, pu2, cfg["PU2"]["threshold"]),
            self._result("PU3", pu3_result, pu3, cfg["PU3"]["threshold"]),
        ]

    def _squat(self, frames: list[Mapping], view: str,
               forced_status: str | None) -> list[tuple[str, str, float | None]]:
        cfg = self.rules["squat"]
        side = self.nearest_side(frames, "leg")
        movement = self._movement(frames, "squat", side)
        common = forced_status is None and movement is not None

        sq1 = sq2 = sq3 = None
        indices = []
        knee_values = []
        for index, frame in enumerate(frames):
            if not self.valid_world_frame(frame):
                continue
            world = np.asarray(frame["world"], dtype=float)
            vis = np.asarray(frame.get("vis", np.zeros(33)), dtype=float)
            value = self.angle(world, vis, f"{side}_hip", f"{side}_knee", f"{side}_ankle")
            if value is not None:
                knee_values.append(value)
                indices.append(index)

        if common and knee_values:
            bottom_index = indices[int(np.argmin(knee_values))]
            sq1 = self.median_three(
                frames, bottom_index,
                (f"{side}_hip", f"{side}_knee", f"{side}_ankle"),
                lambda world, vis: self.angle(world, vis,
                                              f"{side}_hip", f"{side}_knee", f"{side}_ankle"),
            )

        if common and view == "front" and indices:
            bottom_index = indices[int(np.argmin(knee_values))]
            sq2 = self.median_three(
                frames, bottom_index,
                ("left_knee", "right_knee", "left_ankle", "right_ankle"),
                lambda world, vis, img=None: self._knee_ankle_ratio(world, vis, img),
            )

        if common and view == "side" and indices:
            bottom_index = indices[int(np.argmin(knee_values))]
            sq3 = self.median_three(
                frames, bottom_index,
                ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
                lambda world, vis: self.trunk_lean(world, vis),
            )

        sq4 = sq5 = None
        if common and view in ("side", "diagonal") and indices:
            bottom_index = indices[int(np.argmin(knee_values))]
            sq4 = self.median_three(
                frames, bottom_index, (f"{side}_knee", f"{side}_ankle", f"{side}_foot_index"),
                lambda world, vis: self.knee_past_toe(world, vis, side))
        if common and view in ("front", "diagonal"):
            vals = [v for v in (self.stance_ratio(np.asarray(f["world"], float), np.asarray(f.get("vis", np.zeros(33)), float))
                                for f in frames if self.valid_world_frame(f)) if v is not None]
            sq5 = float(np.median(vals)) if vals else None
        sq4_result = ("fail" if sq4 is not None and sq4 > cfg["SQ4"]["threshold"]
                      else "pass" if sq4 is not None else "not_assessable")
        sq5_result = ("fail" if sq5 is not None and not cfg["SQ5"]["threshold_low"] <= sq5 <= cfg["SQ5"]["threshold_high"]
                      else "pass" if sq5 is not None else "not_assessable")
        sq1_result = ("fail" if sq1 is not None and sq1 > cfg["SQ1"]["threshold"]
                      else "pass" if sq1 is not None else "not_assessable")
        sq2_result = ("fail" if sq2 is not None and sq2 < cfg["SQ2"]["threshold"]
                      else "pass" if sq2 is not None else "not_assessable")
        sq3_result = ("fail" if sq3 is not None and sq3 > cfg["SQ3"]["threshold"]
                      else "pass" if sq3 is not None else "not_assessable")
        return [
            self._result("SQ1", sq1_result, sq1, cfg["SQ1"]["threshold"]),
            self._result("SQ2", sq2_result, sq2, cfg["SQ2"]["threshold"]),
            self._result("SQ3", sq3_result, sq3, cfg["SQ3"]["threshold"]),
            self._result("SQ4", sq4_result, sq4, cfg["SQ4"]["threshold"]),
            self._result("SQ5", sq5_result, sq5, f"{cfg['SQ5']['threshold_low']}-{cfg['SQ5']['threshold_high']}"),
        ]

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
