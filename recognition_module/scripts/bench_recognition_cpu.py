"""CPU speed check of the recognition pipeline (Step 3 of the recognition export). Dev videos only.

  python scripts/bench_recognition_cpu.py                          # CPU, GPU hidden (all parts)
  python scripts/bench_recognition_cpu.py --device cuda:0 --parts 1,2,3   # reference on the GPU

Parts (median and p90 after 10 warm-up runs):
  1  MediaPipe heavy per frame (demo PosePool, training settings), 1 and 2 workers -> pose fps.
     Input = what the browser sends: each frame resized to <= 960 px wide, JPEG quality 85;
     timed call = PosePool.detect_jpeg (JPEG decode + MediaPipe), as in the server.
  2  pre-processing per 0.5 s update (3 s buffer): StreamRecognizer.compute time minus its model time
     (30 fps grid, preprocess_clip, last window, not-moving speed).
  3  model per update on the real windows of part 2: live (d) = Recognizer.logits (2 seeds x plain +
     mirror = 4 forward passes of 1 window) and light = logits(single=True) (seed 0, no mirror,
     1 window); torch threads default, 1, 2, 4.
  4  whole pipeline without the camera: JPEG -> MediaPipe (2 workers, running ahead) -> buffer ->
     prediction every 0.5 s (LiveRecognition: vote + set tracker) in the main thread; frames / wall s.
  5  offline: a ~30 s dev video, recognize_video split into pose, live replay and clip_option_d.
Results (numbers only, no frames or videos): results/stage_12_recognition_export/cpu_benchmark.{json,md}.
"""
from __future__ import annotations

import argparse
import os
import sys

if "--device" not in sys.argv or sys.argv[sys.argv.index("--device") + 1] == "cpu":
    # hide the GPU before torch is imported ("-1": on Windows an empty value deletes the variable)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import datetime as dt  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mediapipe as mp  # noqa: E402
import torch  # noqa: E402

from demo_app.backend.pose import PosePool  # noqa: E402
from demo_app.backend.settings import demo_config  # noqa: E402
from src.inference.recognize import (LiveRecognition, _run, check_allowed, clip_option_d,  # noqa: E402
                                     default_pose_pool, load_recognizer, video_poses)

OUT = REPO / "results/stage_12_recognition_export"
VID = REPO / "data/raw/videos"
VIDEOS = [VID / "squat/squat_1.MOV", VID / "barbell biceps curl/barbell biceps curl_45.mp4",
          VID / "tricep Pushdown/tricep pushdown_42.mp4", VID / "lateral raise/lateral raise_5.MOV",
          VID / "push-up/push-up_53.mp4"]
VIDEO_30S = VID / "chest fly machine/chest fly machine_26.mp4"
WARMUP = 10
MAX_W, JPEG_Q = 960, 85


def stats(ms) -> dict:
    a = np.asarray(ms, float)
    return {"n": int(len(a)), "median_ms": round(float(np.median(a)), 2),
            "p90_ms": round(float(np.percentile(a, 90)), 2), "mean_ms": round(float(a.mean()), 2)}


def machine(device: str) -> dict:
    name = platform.processor()
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    phys = None
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                           capture_output=True, text=True, timeout=30)
        phys = int(r.stdout.strip())
    except Exception:
        pass
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"cpu": name, "physical_cores": phys, "logical_cores": os.cpu_count(),
            "torch_threads_default": torch.get_num_threads(), "torch": torch.__version__,
            "mediapipe": mp.__version__, "opencv": cv2.__version__, "python": platform.python_version(),
            "os": platform.platform(), "device": device, "cuda_visible": torch.cuda.is_available(), "gpu": gpu,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}


def read_jpegs(path: Path, max_frames: int | None = None):
    """Frames as the browser sends them (<= 960 px wide, JPEG q85), kept encoded in memory only."""
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    out, size = [], None
    while max_frames is None or len(out) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        sc = min(1.0, MAX_W / w)
        if sc < 1:
            bgr = cv2.resize(bgr, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
        size = bgr.shape[1], bgr.shape[0]
        out.append(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes())
    cap.release()
    if not out:
        raise FileNotFoundError(f"no frames read from {path}")
    return fps, out, size


# --------------------------------------------------------------------------------------------- parts
def part1(jpegs: list, log) -> dict:
    res = {}
    for workers in (1, 2):
        pool = PosePool(workers)
        for j in jpegs[:WARMUP]:
            pool.detect_jpeg(j)
        lat = []

        def timed(j):
            t0 = time.perf_counter()
            pool.detect_jpeg(j)
            return 1000 * (time.perf_counter() - t0)

        t0 = time.perf_counter()
        if workers == 1:
            lat = [timed(j) for j in jpegs]
        else:
            with ThreadPoolExecutor(workers) as ex:
                lat = list(ex.map(timed, jpegs))
        wall = time.perf_counter() - t0
        res[f"workers_{workers}"] = {**stats(lat), "pose_fps": round(len(jpegs) / wall, 2)}
        log(f"  part 1, {workers} worker(s): {res[f'workers_{workers}']}")
    return res


def part2_replay(rec, poses: list, log):
    """Replay every video's landmarks through LiveRecognition; time compute() and split off the model
    time it reports; keep each classified window for part 3."""
    windows, pre_ms, model_ms, statuses = [], [], [], []
    orig = rec.logits

    def capture(x, *a, **k):
        windows.append(x.clone())
        return orig(x, *a, **k)

    rec.logits = capture
    try:
        for k, (ts, present, world, vis) in enumerate(poses):
            live = LiveRecognition(rec)
            for i, t in enumerate(ts):
                p = bool(present[i])
                live.add_frame(t, p, world[i] if p else None, vis[i] if p else None)
                job = live.begin(t)
                if job is None:
                    continue
                t0 = time.perf_counter()
                r = live.compute(job)
                total = 1000 * (time.perf_counter() - t0)
                live.finish(job, r)
                if r is None:
                    continue
                statuses.append(r["status"])
                if r["status"] == "ok":
                    pre_ms.append(total - r["model_ms"])
                    model_ms.append(r["model_ms"])
                else:
                    pre_ms.append(total)                   # no_body / not_moving: no model run
    finally:
        rec.logits = orig
    w = pre_ms[WARMUP:]
    res = {"preprocessing": stats(w), "model_inside_compute": stats(model_ms[WARMUP:]),
           "updates": len(pre_ms), "status_counts": {s: statuses.count(s) for s in sorted(set(statuses))}}
    log(f"  part 2: {res}")
    return res, windows


def part3(rec, windows: list, log) -> dict:
    default = torch.get_num_threads()
    res = {}
    for th in (default, 1, 2, 4):
        torch.set_num_threads(th)
        row = {}
        for name, single in (("live_d", False), ("light", True)):
            for x in windows[:WARMUP]:                      # x = (1, 3, 4, T, V, 1), as compute() passes it
                rec.logits(x, single=single)
            ms = []
            for x in windows:
                t0 = time.perf_counter()
                rec.logits(x, single=single)
                ms.append(1000 * (time.perf_counter() - t0))
            row[name] = stats(ms)
        res[f"threads_{th}" + ("_default" if th == default else "")] = row
        log(f"  part 3, torch threads {th}: {row}")
    torch.set_num_threads(default)
    return res


def part4(rec, clips: list, log) -> dict:
    pool = PosePool(2)
    for j in clips[0][1][:WARMUP]:
        pool.detect_jpeg(j)
    rows, frames, wall_all, step_ms = [], 0, 0.0, []
    for fps, jpegs, name in clips:
        live = LiveRecognition(rec)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(pool.size) as ex:
            for i, r in enumerate(ex.map(pool.detect_jpeg, jpegs)):
                t = i / fps
                live.add_frame(t, r.present, r.world, r.vis)
                s0 = time.perf_counter()
                if live.step(t):
                    step_ms.append(1000 * (time.perf_counter() - s0))
        live.end()
        wall = time.perf_counter() - t0
        rows.append({"video": name, "frames": len(jpegs), "wall_s": round(wall, 2),
                     "fps": round(len(jpegs) / wall, 2), "sets": [s["label"] for s in live.tracker.closed]})
        frames += len(jpegs)
        wall_all += wall
        log(f"  part 4: {rows[-1]}")
    return {"videos": rows, "frames": frames, "pipeline_fps": round(frames / wall_all, 2),
            "update_under_load": stats(step_ms[WARMUP:])}


def part5(rec, log) -> dict:
    check_allowed(VIDEO_30S)
    pool = default_pose_pool(2)
    t0 = time.perf_counter()
    fps, present, world, _, vis = video_poses(VIDEO_30S, pool)
    t1 = time.perf_counter()
    ts = np.arange(len(present)) / fps
    _run(ts, present, world, vis, rec, fps, "video", events=True, option_d=False)
    t2 = time.perf_counter()
    d = clip_option_d(rec, world, present, fps)
    t3 = time.perf_counter()
    dur = float(len(present) / fps)
    res = {"video": VIDEO_30S.name, "duration_s": round(dur, 2), "frames": int(len(present)),
           "pose_s": round(t1 - t0, 2), "live_replay_s": round(t2 - t1, 2),
           "clip_option_d_s": round(t3 - t2, 2), "clip_option_d_windows": d["n_windows"],
           "clip_option_d_label": d["label"], "total_s": round(t3 - t0, 2),
           "total_per_video_second": round((t3 - t0) / dur, 2),
           "note": "pose on the native frames (recognize_video), 2 workers"}
    log(f"  part 5: {res}")
    return res


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--parts", default="1,2,3,4,5")
    ap.add_argument("--pose-frames", type=int, default=80, help="frames per video for part 1 (5 videos)")
    a = ap.parse_args()
    parts = {int(p) for p in a.parts.split(",")}
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / f"bench_{a.device.replace(':', '')}.log"
    logf = log_path.open("w", encoding="utf-8")

    def log(m):
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()

    for v in VIDEOS:
        check_allowed(v)
    rec = load_recognizer(a.device)
    if a.device == "cpu":
        assert not torch.cuda.is_available() and str(rec.device) == "cpu", "GPU not hidden"
    info = machine(str(rec.device))
    log(f"{dt.datetime.now():%Y-%m-%d %H:%M}  {info}")
    out = {"date": dt.date.today().isoformat(), "machine": info, "model_version": rec.model_version,
           "settings": {"stream": demo_config()["stream"], "pose": demo_config()["pose"],
                        "browser_frames": f"<= {MAX_W} px wide, JPEG q{JPEG_Q}", "warmup": WARMUP},
           "videos": [str(v.relative_to(REPO)).replace("\\", "/") for v in VIDEOS]}

    clips = []
    for v in VIDEOS:
        fps, jp, size = read_jpegs(v)
        clips.append((fps, jp, v.name))
        log(f"read {v.name}: {len(jp)} frames at {fps:.2f} fps, sent as {size[0]}x{size[1]} JPEG")
    if 1 in parts:
        sample = [j for _, jp, _ in clips for j in jp[:a.pose_frames]]
        out["part1_mediapipe"] = part1(sample, log)
    if parts & {2, 3}:
        pool = PosePool(2)
        poses = []
        with ThreadPoolExecutor(2) as ex:
            for fps, jp, _ in clips:
                rs = list(ex.map(pool.detect_jpeg, jp))
                poses.append((np.arange(len(rs)) / fps, np.array([r.present for r in rs]),
                              [r.world for r in rs], [r.vis for r in rs]))
        out["part2_preprocessing"], windows = part2_replay(rec, poses, log)
        if 3 in parts:
            out["part3_model"] = part3(rec, windows, log)
    if 4 in parts:
        out["part4_pipeline"] = part4(rec, clips, log)
    if 5 in parts:
        out["part5_offline_30s"] = part5(rec, log)

    path = OUT / "cpu_benchmark.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["cpu" if a.device == "cpu" else "gpu_reference"] = out
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    log(f"wrote {path}")
    logf.close()


if __name__ == "__main__":
    main()
