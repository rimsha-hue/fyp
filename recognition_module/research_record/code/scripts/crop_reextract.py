"""Second MediaPipe pass on a person crop for the 45 Instagram v3 clips (CPU; no training).

Person box per frame = landmark box of the existing primary pose (pose[0] of
skeletons_v2_new_v3_train; for deadlift_11 c1/c2 that is the baked tracked person).
Box gap-filled, rolling median 15 + mean 9 frames, square crop with 25 % margin
(person ~67 % of crop height), resized to 512 px, MediaPipe heavy IMAGE (num_poses 2,
conf 0.5, as the original pass). The pose nearest the crop centre is kept; landmarks are
mapped back to original-frame normalized coords (z on the x scale), visibility kept,
world landmarks as MediaPipe returns them. Same JSON format as the original pass, plus a
"crop" block. Writes a NEW tree; an existing JSON is never overwritten.

  python scripts/crop_reextract.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src/pipeline"))
from src.research.crop import cut, landmark_boxes, pick_pose, smooth_boxes, square_crop, to_frame  # noqa: E402
from src.research.quality import load_candidates  # noqa: E402

OLD = REPO / "data/processed/skeletons_v2_new_v3_train"
OUT = REPO / "data/processed/skeletons_v2_new_v3_crop"
MODEL = REPO / "models/pose_landmarker_heavy.task"
MARGIN, OUT_SIZE, MED_K, MEAN_K = 0.25, 512, 15, 9
_LM = None


def _names():
    from extract_frame_skeletons import LANDMARK_NAMES
    return LANDMARK_NAMES


def _init():
    global _LM
    from extract_frame_skeletons import create_landmarker
    _LM = create_landmarker(MODEL, "IMAGE", 2, 0.5)


def _jdict(xyz, vis):
    return {n: {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "visibility": float(v)}
            for n, p, v in zip(_names(), xyz, vis)}


def _bbox(xy):
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    return {"xmin": float(x0), "ymin": float(y0), "xmax": float(x1), "ymax": float(y1),
            "area": float((x1 - x0) * (y1 - y0))}


def do_clip(job):
    import cv2
    import mediapipe as mp

    name, frames_dir, settings = job
    src, dst = OLD / name, OUT / name
    files = sorted(src.glob("frame_*.json"))
    heads = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    W, H = heads[0]["width"], heads[0]["height"]
    cands = load_candidates(src)
    present = np.array([bool(c) for c in cands])
    xy = np.stack([c[0]["img"] if c else np.zeros((33, 2), np.float32) for c in cands])
    boxes = smooth_boxes(landmark_boxes(xy, present, W, H), MED_K, MEAN_K)
    dst.mkdir(parents=True, exist_ok=True)
    n_pose, n_skip, t_run = 0, 0, 0.0
    for f, head, box in zip(files, heads, boxes):
        out = dst / f.name
        if out.exists():
            old = json.loads(out.read_text(encoding="utf-8")).get("extraction")
            if old != settings:
                raise RuntimeError(f"{out} exists with different settings; not overwriting")
            n_skip += 1
            continue
        t0 = time.perf_counter()
        img = cv2.imread(str(REPO / frames_dir / head["frame"]))
        x0, y0, s = square_crop(box, MARGIN)
        payload = {"frame": head["frame"], "width": W, "height": H, "has_pose": False,
                   "num_poses_detected": 0, "coord_note": head["coord_note"],
                   "joints": {}, "world_joints": {}, "extraction": settings,
                   "primary_bbox": None, "other_poses": [],
                   "crop": {"x0": round(x0), "y0": round(y0), "side": round(x0 + s) - round(x0),
                            "out_size": OUT_SIZE, "pose_index_in_crop": None,
                            "source_primary_present": bool(head.get("has_pose"))}}
        if "selection_override" in head:
            payload["source_selection_override"] = head["selection_override"]
        if img is None:
            payload["error"] = "unreadable"
        else:
            crop = cv2.cvtColor(cut(img, x0, y0, s, OUT_SIZE), cv2.COLOR_BGR2RGB)
            res = _LM.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
            poses = res.pose_landmarks or []
            if poses:
                arr = [np.array([[l.x, l.y, l.z] for l in p]) for p in poses]
                vis = [np.array([l.visibility for l in p]) for p in poses]
                k = pick_pose([a[:, :2] for a in arr])
                order = [k] + [i for i in range(len(poses)) if i != k]
                mapped = {i: to_frame(arr[i], x0, y0, s, W, H) for i in order}
                wl = res.pose_world_landmarks or []

                def world(i):
                    if i < len(wl):
                        return _jdict(np.array([[l.x, l.y, l.z] for l in wl[i]]),
                                      [getattr(l, "visibility", 0.0) for l in wl[i]])
                    return {}
                payload.update(has_pose=True, num_poses_detected=len(poses),
                               joints=_jdict(mapped[k], vis[k]), world_joints=world(k),
                               primary_bbox=_bbox(mapped[k][:, :2]),
                               other_poses=[{"pose_index": i, "bbox": _bbox(mapped[i][:, :2]),
                                             "joints": _jdict(mapped[i], vis[i]),
                                             "world_joints": world(i)} for i in order[1:]])
                payload["crop"]["pose_index_in_crop"] = k
                n_pose += 1
        t_run += time.perf_counter() - t0
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"clip": name, "frames": len(files), "old_present": int(present.sum()),
            "new_present": n_pose, "skipped_existing": n_skip, "sec": round(t_run, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--clips", nargs="*", help="subset (default: the 45 Instagram clips)")
    a = ap.parse_args()
    from extract_frame_skeletons import extraction_settings
    settings = extraction_settings(MODEL, "IMAGE", 2, 0.5)
    settings.update(primary_pose="pose nearest the crop centre",
                    crop={"box": "landmark box of skeletons_v2_new_v3_train primary pose",
                          "smoothing": f"gap fill, rolling median {MED_K} + mean {MEAN_K}",
                          "margin": MARGIN, "square": True, "out_size": OUT_SIZE})
    man = pd.read_csv(REPO / "results/stage_6_sgkf_split/manifest_dev_v3.csv").drop_duplicates("name")
    names = sorted(man[man.source == "instagram_v3"].name)
    assert len(names) == 45
    if a.clips:
        names = [n for n in names if n in set(a.clips)]
    fd = pd.read_csv(REPO / "results/stage_4_new_data_v3/extra_train_manifest_v3.csv").set_index("name")["frames_dir"]
    jobs = [(n, fd[n], settings) for n in names]
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as p:
        rows = []
        for r in p.imap_unordered(do_clip, jobs):
            rows.append(r)
            print(f"[{time.time() - t0:6.0f}s] {r}", flush=True)
    wall = time.time() - t0
    df = pd.DataFrame(rows).sort_values("clip")
    logs = REPO / "results/stage_6_sgkf_split/crop_test"
    logs.mkdir(parents=True, exist_ok=True)
    df.to_csv(logs / "crop_extraction.csv", index=False)
    done = df.frames.sum() - df.skipped_existing.sum()
    speed = {"workers": a.workers, "frames_processed": int(done), "wall_sec": round(wall, 1),
             "fps_total_cpu": round(done / wall, 1) if wall else None,
             "fps_per_worker_cpu": round(done / df.sec.sum(), 2) if df.sec.sum() else None,
             "note": "MediaPipe heavy, CPU (no GPU delegate for MediaPipe Python on Windows); "
                     "per-worker fps includes JPEG read + crop + JSON write"}
    if done:
        (logs / "crop_speed.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    print(speed)


if __name__ == "__main__":
    main()
