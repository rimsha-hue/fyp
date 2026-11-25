"""
Convert raw/world skeleton JSONs into relative coordinates.

Relative formula (per frame):
  mid_hip = (left_hip + right_hip) / 2
  mid_shoulder = (left_shoulder + right_shoulder) / 2
  torso = ||mid_shoulder - mid_hip||
  p_rel = (p - mid_hip) / torso

Optional: rotate so left→right shoulder aligns with +X.

Input:
  output/skeletons/<exercise>/<video>/frame_XXXXXX.json

Output:
  output/skeletons_rel/<exercise>/<video>/frame_XXXXXX.json
  output/skeletons_rel/<exercise>/<video>/relative.npy   # (T, 33, 3) float32

Usage:
  python scripts/make_relative_coords.py
  python scripts/make_relative_coords.py --skip barbell_biceps_curl
  python scripts/make_relative_coords.py --only bench_press
  python scripts/make_relative_coords.py --align-shoulders
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from tqdm import tqdm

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

NAME_TO_IDX = {n: i for i, n in enumerate(LANDMARK_NAMES)}
EPS = 1e-6


def joints_dict_to_array(joints: dict) -> np.ndarray | None:
    """Return (33, 3) xyz or None if incomplete."""
    if not joints:
        return None
    arr = np.zeros((33, 3), dtype=np.float32)
    for name, idx in NAME_TO_IDX.items():
        j = joints.get(name)
        if j is None:
            return None
        arr[idx, 0] = float(j["x"])
        arr[idx, 1] = float(j["y"])
        arr[idx, 2] = float(j["z"])
    return arr


def align_shoulders_xy(coords: np.ndarray) -> np.ndarray:
    """Rotate around mid-hip (origin) so left→right shoulder is along +X (in xy)."""
    ls = coords[NAME_TO_IDX["left_shoulder"], :2]
    rs = coords[NAME_TO_IDX["right_shoulder"], :2]
    v = rs - ls
    norm = float(np.linalg.norm(v))
    if norm < EPS:
        return coords
    # angle of shoulder vector vs +X
    angle = math.atan2(float(v[1]), float(v[0]))
    c, s = math.cos(-angle), math.sin(-angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    out = coords.copy()
    out[:, :2] = out[:, :2] @ rot.T
    return out


def to_relative(coords: np.ndarray, align_shoulders: bool = False) -> tuple[np.ndarray, dict]:
    """
    coords: (33, 3) world or image xyz
    returns relative (33, 3) and meta dict
    """
    lh = coords[NAME_TO_IDX["left_hip"]]
    rh = coords[NAME_TO_IDX["right_hip"]]
    ls = coords[NAME_TO_IDX["left_shoulder"]]
    rs = coords[NAME_TO_IDX["right_shoulder"]]

    mid_hip = 0.5 * (lh + rh)
    mid_shoulder = 0.5 * (ls + rs)
    torso = float(np.linalg.norm(mid_shoulder - mid_hip))
    if torso < EPS:
        torso = EPS

    rel = (coords - mid_hip) / torso
    if align_shoulders:
        rel = align_shoulders_xy(rel)

    meta = {
        "mid_hip": mid_hip.tolist(),
        "mid_shoulder": mid_shoulder.tolist(),
        "torso_length": torso,
        "align_shoulders": align_shoulders,
    }
    return rel.astype(np.float32), meta


def load_source_coords(payload: dict) -> tuple[np.ndarray | None, str]:
    """Prefer world_joints; fall back to image joints."""
    world = joints_dict_to_array(payload.get("world_joints") or {})
    if world is not None:
        return world, "world_joints"
    image = joints_dict_to_array(payload.get("joints") or {})
    if image is not None:
        return image, "joints"
    return None, "none"


def array_to_joints_dict(arr: np.ndarray, vis: dict | None = None) -> dict:
    out = {}
    for name, idx in NAME_TO_IDX.items():
        item = {
            "x": float(arr[idx, 0]),
            "y": float(arr[idx, 1]),
            "z": float(arr[idx, 2]),
        }
        if vis and name in vis:
            item["visibility"] = float(vis[name].get("visibility", 0.0))
        out[name] = item
    return out


def process_video(
    video_dir: Path,
    out_dir: Path,
    align_shoulders: bool = False,
    skip_existing: bool = True,
) -> dict:
    frames = sorted(video_dir.glob("frame_*.json"))
    if not frames:
        return {"frames": 0, "ok": 0, "skipped": 0, "failed": 0}

    out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = out_dir / "relative.npy"

    if skip_existing and npy_path.exists() and all(
        (out_dir / f"{p.stem}.json").exists() for p in frames
    ):
        return {"frames": len(frames), "ok": 0, "skipped": len(frames), "failed": 0}

    rel_seq: list[np.ndarray] = []
    ok = skipped = failed = 0
    extraction = None  # carried over from v2 JSONs (absent in v1)

    for frame_path in frames:
        out_json = out_dir / f"{frame_path.stem}.json"
        try:
            payload = json.loads(frame_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            failed += 1
            rel_seq.append(np.zeros((33, 3), dtype=np.float32))
            continue

        if extraction is None and payload.get("extraction"):
            extraction = payload["extraction"]

        if not payload.get("has_pose", False):
            failed += 1
            rel_payload = {
                "frame": payload.get("frame", frame_path.name.replace(".json", ".jpg")),
                "has_pose": False,
                "source": "none",
                "coord_note": "relative: mid_hip origin, scaled by torso length",
                "relative_joints": {},
                "meta": {},
            }
            if extraction is not None:
                rel_payload["extraction"] = extraction
            out_json.write_text(json.dumps(rel_payload, indent=2), encoding="utf-8")
            rel_seq.append(np.zeros((33, 3), dtype=np.float32))
            continue

        coords, source = load_source_coords(payload)
        if coords is None:
            failed += 1
            rel_seq.append(np.zeros((33, 3), dtype=np.float32))
            continue

        rel, meta = to_relative(coords, align_shoulders=align_shoulders)
        vis_src = payload.get("world_joints") or payload.get("joints") or {}
        rel_payload = {
            "frame": payload.get("frame", frame_path.name.replace(".json", ".jpg")),
            "has_pose": True,
            "source": source,
            "coord_note": "relative: (p - mid_hip) / torso_length; optional shoulder +X align",
            "relative_joints": array_to_joints_dict(rel, vis_src),
            "meta": meta,
        }
        if extraction is not None:
            rel_payload["extraction"] = extraction
        out_json.write_text(json.dumps(rel_payload, indent=2), encoding="utf-8")
        rel_seq.append(rel)
        ok += 1

    arr = np.stack(rel_seq, axis=0) if rel_seq else np.zeros((0, 33, 3), dtype=np.float32)
    np.save(npy_path, arr)
    if extraction is not None:
        # sidecar: relative.npy itself cannot carry the extraction settings
        (out_dir / "relative_meta.json").write_text(json.dumps({
            "extraction": extraction,
            "frames": len(frames), "ok": ok, "no_pose_or_failed": failed,
            "align_shoulders": align_shoulders,
            "missing_frames": "zero-filled rows (unchanged from v1)",
        }, indent=2), encoding="utf-8")
    return {"frames": len(frames), "ok": ok, "skipped": skipped, "failed": failed}


def main() -> None:
    root = Path(__file__).resolve().parents[2]  # gym-form-coach
    parser = argparse.ArgumentParser(description="Build relative skeleton coordinates")
    parser.add_argument(
        "--skeletons-root",
        type=Path,
        default=root / "data" / "processed" / "skeletons",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=root / "data" / "processed" / "skeletons_rel",
    )
    parser.add_argument("--only", type=str, default=None, help="Only this exercise slug")
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        help="Exercise slug to skip (repeatable)",
    )
    parser.add_argument(
        "--align-shoulders",
        action="store_true",
        help="Rotate so shoulder line aligns with +X",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if relative outputs exist",
    )
    args = parser.parse_args()

    if not args.skeletons_root.is_dir():
        raise FileNotFoundError(f"Skeletons not found: {args.skeletons_root}")

    exercises = sorted(p for p in args.skeletons_root.iterdir() if p.is_dir())
    skip = set(args.skip)
    if args.only:
        exercises = [p for p in exercises if p.name == args.only]
        if not exercises:
            raise FileNotFoundError(f"Exercise not found: {args.only}")
    exercises = [p for p in exercises if p.name not in skip]

    print(
        f"Relative coords for {len(exercises)} exercise(s) "
        f"(align_shoulders={args.align_shoulders})"
    )
    print(f"In : {args.skeletons_root}")
    print(f"Out: {args.out_root}")

    for ex_dir in exercises:
        video_dirs = sorted(p for p in ex_dir.iterdir() if p.is_dir())
        print(f"\n===== {ex_dir.name} ({len(video_dirs)} videos) =====")
        total_ok = total_fail = total_skip = 0
        for video_dir in tqdm(video_dirs, desc=ex_dir.name, unit="vid"):
            stats = process_video(
                video_dir=video_dir,
                out_dir=args.out_root / ex_dir.name / video_dir.name,
                align_shoulders=args.align_shoulders,
                skip_existing=not args.force,
            )
            total_ok += stats["ok"]
            total_fail += stats["failed"]
            total_skip += stats["skipped"]
        print(
            f"Done {ex_dir.name}: ok_frames={total_ok}, "
            f"no_pose/fail={total_fail}, skipped={total_skip}"
        )

    print("\n===== RELATIVE COORDS DONE =====")
    print(f"Saved under: {args.out_root}")


if __name__ == "__main__":
    main()
