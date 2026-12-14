"""Export a trace (Stage 11 R1): the live path simulated on capture timestamps, written as JSON lines.

Input: a video (MediaPipe with exactly the demo pose settings, demo_app/backend/pose.PosePool) or an
existing skeleton frame-JSON folder (v2 extraction; pose[0] via quality.gate_clip, as training).

Per capture frame (timestamp = frame index / fps):
  - "frame":       FrameSample (src/live/contracts.py) + two extra keys:
                   "skel"   the normalised 19-joint skeleton of this frame (model input coordinates, for
                            A-raw): last point of the live 30 fps grid ending at this frame, after the same
                            preprocess_clip as recognition; null where missing / masked;
                   "angles" {class: angle in degrees} from RepCounter.measure (reps.yaml, one counter per
                            class, reused unchanged).
  - "recognition": RecognitionEvent every predict_every_s, from the existing StreamRecognizer
                   (snapshot -> compute -> apply) with model.mode = final_a2 (status "ok" with a vote below
                   the UI threshold is written as "uncertain").
  - "feature":     FeatureSample per GCN time step. A feature window (60 grid frames, same live clip
                   building) ends every 4 grid frames (= one GCN step); the GCN map before pooling is taken
                   from the same forward pass as the logits, averaged over the 2 seeds (original orientation)
                   and over joints. Steps later than the last written step are kept (all 15 for the first
                   window, the last one afterwards), so the feature stream has no gaps while a body is seen.
                   Step k of a window ending at t_end has timestamp t_end - (win - 1 - (4k + 1.5)) / 30.
The first line is a "meta" record; a "summary" record closes the file.

  python scripts/export_trace.py --clip "squat/squat_6"                          # dev clip, frame JSONs
  python scripts/export_trace.py --video path.mp4 --name s03_squat_60457274       # video, MediaPipe
Output: workdir/research/s11_traces/<name>.jsonl (workdir is not committed). CPU by default.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo_app.backend.recognizer import Recognizer, StreamRecognizer, to_grid  # noqa: E402
from demo_app.backend.reps import RepCounter  # noqa: E402
from demo_app.backend.settings import demo_config, reps_config  # noqa: E402
from src.live.contracts import FeatureSample, FrameSample, RecognitionEvent, jsonable  # noqa: E402
from src.research.quality import gate_clip  # noqa: E402

OUT = REPO / "workdir/research/s11_traces"
SPLIT = REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json"
MANIFEST = REPO / "results/stage_6_sgkf_split/manifest_dev_v3.csv"
DEV_SKEL = REPO / "data/processed/skeletons_v2_dev_v3"
POSE_CACHE = OUT / "pose_cache"
FIT3D_TEST = re.compile(r"[\\/]s(08|09|10|11)[\\/_]", re.I)     # Fit3D rep test subjects: never opened


# ------------------------------------------------------------------------------------------ guards
def check_allowed(path: str, clip: str | None = None):
    if FIT3D_TEST.search(str(path)):
        raise PermissionError(f"Fit3D s08-s11 are the rep test set; refusing {path}")
    if clip is not None:
        split = json.loads(SPLIT.read_text(encoding="utf-8"))
        if clip in set(split["test"]):
            raise PermissionError(f"{clip} is a Stage 9 test clip; refusing")


# ------------------------------------------------------------------------------------------ inputs
def poses_from_video(video: Path, workers: int, cache: Path | None):
    """Every frame through the demo PosePool -> (fps, present (T,), world (T,33,3), img (T,33,2), vis (T,33))."""
    import cv2
    if cache is not None and cache.exists():
        z = np.load(cache)
        return float(z["fps"]), z["present"], z["world"], z["img"], z["vis"]
    from demo_app.backend.pose import PosePool
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr)
    cap.release()
    if not frames or not fps > 0:
        raise RuntimeError(f"could not read {video}")
    pool = PosePool(workers=workers)
    with ThreadPoolExecutor(pool.size) as ex:
        res = list(ex.map(pool.detect_bgr, frames))
    T = len(res)
    present = np.array([r.present for r in res])
    world = np.full((T, 33, 3), np.nan, np.float32)
    img = np.full((T, 33, 2), np.nan, np.float32)
    vis = np.zeros((T, 33), np.float32)
    for i, r in enumerate(res):
        if r.present:
            world[i], img[i], vis[i] = r.world, r.img, r.vis
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, fps=fps, present=present, world=world, img=img, vis=vis)
    return fps, present, world, img, vis


def poses_from_folder(folder: Path, rec: Recognizer):
    g = gate_clip(folder, rec.dcfg.quality, selection="pose0")
    present = g["present"].astype(bool)
    world = g["world"].astype(np.float32)
    img = g["img"][..., :2].astype(np.float32)
    vis = np.nan_to_num(g["vis"]).astype(np.float32)
    return present, world, img, vis


# ------------------------------------------------------------------------------------- live pieces
def live_clip(sr: StreamRecognizer, t_end: float):
    """The clip StreamRecognizer.compute would build for a window ending at t_end, from the frames
    captured up to t_end only. Returns (clip, valid) or (None, None)."""
    rec = sr.rec
    if not sr.ts:
        return None, None
    ts = np.array(sr.ts)
    k = int(np.searchsorted(ts, t_end + 1e-9, side="right"))
    if k == 0:
        return None, None
    x, valid = to_grid(ts[:k], np.array(sr.present[:k]), np.stack(sr.world[:k]), t_end,
                       sr.n_grid, rec.target_fps, sr.max_gap)
    if valid.sum() == 0:
        return None, None
    return rec.clip_from_pose0(x, valid, rec.target_fps), valid


def frame_skeleton(sr: StreamRecognizer, t: float):
    clip, valid = live_clip(sr, t)
    if clip is None or not valid[-1]:
        return None
    j = clip["joints"][-1].astype(np.float32).copy()
    j[~clip["joint_mask"][-1].astype(bool)] = np.nan
    return j


# --------------------------------------------------------------------------------------------- main
def export(name: str, ts: np.ndarray, present, world, img, vis, rec: Recognizer, source: dict,
           feat_every: int = 4, out_dir: Path = OUT) -> dict:
    sr = StreamRecognizer(rec)
    thr = float(demo_config()["ui"]["threshold"])
    counters = {c: RepCounter(c) for c in reps_config()["classes"]}
    fps_g = rec.target_fps
    feat_dt = feat_every / fps_g
    win_s = rec.win / fps_g
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.jsonl"
    n = {"frames": 0, "features": 0, "feature_windows": 0, "feature_windows_failed": 0}
    rec_status: list = []
    first_stable = None
    last_feat_t = -np.inf
    next_feat_t = None
    t0_wall = time.perf_counter()
    with path.open("w", encoding="utf-8") as fh:
        def put(d):
            fh.write(json.dumps(d, allow_nan=False) + "\n")

        put(jsonable({"type": "meta", "name": name, "source": source, "frames": int(len(ts)),
                      "model_version": rec.model_version, "mode": rec.mode, "classes": rec.classes,
                      "device": str(rec.device), "threshold": thr, "stream": demo_config()["stream"],
                      "feature": {"window_frames": rec.win, "grid_fps": fps_g, "every_grid_frames": feat_every,
                                  "pool": "mean over joints, mean over seeds, original orientation"},
                      "skel_layout": rec.layout.names, "angles": list(counters)}))
        for i, t in enumerate(ts):
            t = float(t)
            p = bool(present[i])
            sr.add(t, p, world[i] if p else None, vis[i] if p else None)
            # ---- frame (+ normalised skeleton + angles)
            fs = FrameSample(t=t, present=p, world=world[i] if p else None, img=img[i] if p else None,
                             vis=vis[i] if p else None).to_json()
            fs["skel"] = jsonable(frame_skeleton(sr, t)) if p else None
            ang = {}
            for c, rc in counters.items():
                m = rc.measure(world[i], vis[i]) if p else None
                ang[c] = None if m is None else round(float(m["value"]), 2)
            fs["angles"] = ang
            put(fs)
            n["frames"] += 1
            # ---- feature windows every feat_every grid frames, ending at or before this frame
            if next_feat_t is None:
                next_feat_t = float(ts[0]) + win_s
            while next_feat_t <= t + 1e-9:
                te = next_feat_t
                next_feat_t += feat_dt
                clip, _ = live_clip(sr, te)
                xw = None if clip is None else rec.last_window(clip)
                if xw is None:
                    n["feature_windows_failed"] += 1
                    continue
                _, F = rec.logits(xw[None], return_features=True)
                F = F[0]                                            # (C, T')
                r = rec.win / F.shape[1]
                n["feature_windows"] += 1
                for k in range(F.shape[1]):
                    tk = te - (rec.win - 1 - (r * k + (r - 1) / 2)) / fps_g
                    if tk > last_feat_t + 1e-6:
                        put(FeatureSample(t=tk, feat=F[:, k], model_version=rec.model_version).to_json())
                        last_feat_t = tk
                        n["features"] += 1
            # ---- recognition every predict_every_s (the live StreamRecognizer, unchanged)
            if sr.due(t):
                snap = sr.snapshot(t)
                win = (t - (rec.win - 1) / fps_g, t)
                if snap is None:
                    ev = RecognitionEvent(t=t, window=win, status="warming", model_version=rec.model_version)
                else:
                    res = sr.compute(snap)
                    st = sr.apply(res, thr)
                    if res["status"] == "ok":
                        status = "uncertain" if st["not_sure"] else "ok"
                        ev = RecognitionEvent(t=t, window=win, status=status, raw_label=st["raw"],
                                              probs=res["p"], voted_label=st["label"],
                                              voted_conf=st["conf"], stable=bool(st["stable"]),
                                              model_version=rec.model_version)
                    else:
                        ev = RecognitionEvent(t=t, window=win, status=res["status"],
                                              model_version=rec.model_version)
                if ev.stable and first_stable is None:
                    first_stable = (t - float(ts[0]), ev.voted_label)
                rec_status.append(ev.status)
                d = ev.to_json()
                if snap is not None and res.get("speed") is not None and np.isfinite(res["speed"]):
                    d["speed"] = round(float(res["speed"]), 4)
                put(d)
        k = len(rec_status)
        share = {s: round(rec_status.count(s) / k, 3) if k else 0.0
                 for s in ("ok", "uncertain", "not_moving", "no_body", "warming")}
        summ = {"type": "summary", "name": name, **n, "recognition_events": k, "share": share,
                "first_stable_s": None if first_stable is None else round(first_stable[0], 2),
                "first_stable_label": None if first_stable is None else first_stable[1],
                "duration_s": round(float(ts[-1] - ts[0]), 2), "present_frames": int(np.sum(present)),
                "wall_s": round(time.perf_counter() - t0_wall, 1)}
        put(jsonable(summ))
    summ["path"] = str(path)
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", help="dev clip name (manifest_dev_v3), read from skeletons_v2_dev_v3")
    src.add_argument("--skeletons", help="a skeleton frame-JSON folder (needs --fps)")
    src.add_argument("--video", help="a video file (MediaPipe, demo settings)")
    ap.add_argument("--name", help="trace name (default from the input)")
    ap.add_argument("--fps", type=float, help="capture fps of a --skeletons folder")
    ap.add_argument("--mode", default="final_a2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=4, help="MediaPipe landmarkers (stateless IMAGE mode)")
    ap.add_argument("--feat-every", type=int, default=4, help="grid frames between feature windows")
    a = ap.parse_args()

    rec = Recognizer(mode=a.mode, device=a.device)
    if a.clip:
        import pandas as pd
        check_allowed(a.clip, clip=a.clip)
        man = pd.read_csv(MANIFEST, dtype={"subject_id": str}).drop_duplicates("name").set_index("name")
        fps = float(man.loc[a.clip, "effective_fps"])
        present, world, img, vis = poses_from_folder(DEV_SKEL / a.clip, rec)
        name = a.name or "dev__" + a.clip.replace("/", "__").replace(" ", "_")
        source = {"kind": "dev_clip", "clip": a.clip, "class": man.loc[a.clip, "class"], "fps": fps,
                  "skeletons": str((DEV_SKEL / a.clip).relative_to(REPO))}
    elif a.skeletons:
        check_allowed(a.skeletons)
        if not a.fps:
            ap.error("--skeletons needs --fps")
        fps = a.fps
        present, world, img, vis = poses_from_folder(Path(a.skeletons), rec)
        name = a.name or Path(a.skeletons).name
        source = {"kind": "skeletons", "path": a.skeletons, "fps": fps}
    else:
        check_allowed(a.video)
        name = a.name or Path(a.video).stem
        fps, present, world, img, vis = poses_from_video(Path(a.video), a.workers, POSE_CACHE / f"{name}.npz")
        source = {"kind": "video", "path": a.video, "fps": fps, "pose": demo_config()["pose"]}
    ts = np.arange(len(present)) / fps
    s = export(name, ts, present, world, img, vis, rec, source, a.feat_every)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
