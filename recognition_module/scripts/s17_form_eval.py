"""Offline form-rule evaluation over the private Stage 17 clip package.

This script uses only clips.csv, reps_r3b.csv, and the package skeleton folders.
It does not estimate or adjust R3b windows and does not train or calibrate models.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.form_rules.engine import FormRuleEngine
from src.research.skeleton_layout import MP


JOINT_NAMES = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def load_frames(folder: Path) -> list[dict]:
    frames = []
    for path in sorted(folder.glob("frame_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("has_pose"):
            frames.append({"present": False, "world": None, "img": None,
                           "vis": None, "t": 0.0})
            continue

        world = np.full((33, 3), np.nan, dtype=np.float32)
        img = np.full((33, 2), np.nan, dtype=np.float32)
        vis = np.zeros(33, dtype=np.float32)
        world_doc = data.get("world_joints", {})
        img_doc = data.get("joints", {})
        for name in JOINT_NAMES:
            point = world_doc.get(name)
            if point is not None:
                index = MP[name]
                world[index] = [point["x"], point["y"], point["z"]]
                vis[index] = float(point.get("visibility", 0.0))
            image_point = img_doc.get(name)
            if image_point is not None:
                index = MP[name]
                img[index] = [image_point["x"], image_point["y"]]
        frames.append({
            "present": True,
            "world": world,
            "img": img,
            "vis": vis,
            "t": 0.0,
        })
    return frames


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--append", action="store_true")
    return parser.parse_args()


def threshold_label(check: str, cfg: dict) -> str | float:
    if check == "BC3":
        return f"{cfg['threshold_top']}/{cfg['threshold_bottom']}"
    return cfg["threshold"]


def main():
    args = parse_args()
    root = args.data_root
    clips = pd.read_csv(root / "clips.csv")
    reps = pd.read_csv(root / "reps_r3b.csv")
    engine = FormRuleEngine()
    skeletons = root / "skeletons"

    exercise_names = {
        "barbell_biceps_curl": "barbell_biceps_curl",
        "push_up": "push_up",
        "squat": "squat",
    }
    joint_names = {"BC1": "elbow", "BC2": "trunk", "BC3": "elbow",
                   "PU1": "body", "PU2": "elbow",
                   "SQ1": "knee", "SQ2": "knee", "SQ3": "trunk"}
    phase_names = {"BC1": "whole_rep", "BC2": "whole_rep", "BC3": "top/bottom",
                   "PU1": "whole_rep", "PU2": "bottom",
                   "SQ1": "bottom", "SQ2": "bottom", "SQ3": "bottom"}

    rows = []
    selected = clips[
        (clips["people_split"] == args.split)
        & (clips["exercise"].isin(exercise_names))
    ]
    for clip in selected.itertuples(index=False):
        frames = load_frames(skeletons / clip.clip_id)
        fps = float(clip.fps)
        for frame_index, frame in enumerate(frames):
            frame["t"] = frame_index / fps
        clip_reps = reps[reps["clip_id"] == clip.clip_id]
        for rep in clip_reps.itertuples(index=False):
            start_t = float(rep.start_frame) / fps
            end_t = float(rep.end_frame) / fps
            results = engine.evaluate_rep(
                exercise_names[clip.exercise],
                frames,
                start_t=start_t,
                end_t=end_t,
                recognition_status="ok",
                recognition_confidence=1.0,
            )
            exercise_cfg = engine.rules[exercise_names[clip.exercise]]
            for check, result, value in results:
                threshold = threshold_label(check, exercise_cfg[check])
                rows.append({
                    "clip_id": clip.clip_id,
                    "rep_number": int(rep.rep_number),
                    "check_id": check,
                    "result": result,
                    "joint": joint_names[check],
                    "rep_phase": phase_names[check],
                    "value": "" if value is None else float(value),
                    "threshold": threshold,
                })

    columns = ["clip_id", "rep_number", "check_id", "result", "joint",
               "rep_phase", "value", "threshold"]
    output = pd.DataFrame(rows, columns=columns)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.append and args.output.exists():
        existing = pd.read_csv(args.output)
        output = pd.concat([existing, output], ignore_index=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output)} rows to {args.output}")


if __name__ == "__main__":
    main()
