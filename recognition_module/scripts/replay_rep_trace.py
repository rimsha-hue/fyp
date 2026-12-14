"""Replay one recording through the live rep counters at chosen frame rates (diagnosis only: frozen settings, no tuning).

    python scripts/replay_rep_trace.py --video my_curls.mp4 --fps 10 30
    python scripts/replay_rep_trace.py --trace rep_trace_webcam.json            # exactly as it ran on /test

--video: every frame goes through the demo's MediaPipe settings once, then the frames are thinned to each rate. A rate
         above the recording's own is refused: frames that were never captured cannot be replayed.
--trace: a file saved on /test (demo_app/backend/rep_trace.py). Frames go in as they arrived; --fps can only thin them.
Both counters see the same frames: the new one (method A + fallback) and the old joint-angle one.

Prints, per rate, both counts and every counted rep (start, peak, end, prominence, elbow swing), and the reps that have
no partner at the other rates. Writes <input>_replay_<fps>.json traces to --out. CPU by default.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    sys.path.insert(0, str(p))

from demo_app.backend.pose import PoseResult  # noqa: E402
from demo_app.backend.rep_trace import TracedLiveReps  # noqa: E402
from demo_app.backend.session import Session  # noqa: E402

OUT = REPO / "workdir/research/rep_traces"
MATCH_S = 0.6           # two reps are the same one if their peaks are this close
NO_IMG = np.full((33, 2), np.nan, np.float32)


def thin(frames: list, fps: float) -> list:
    """Frames nearest after each tick of a regular clock, in time order."""
    fr = sorted(frames, key=lambda f: f["t"])
    half = 0.5 * float(np.median(np.diff([f["t"] for f in fr])))
    out, n = [], 0
    for f in fr:
        if f["t"] - fr[0]["t"] >= n / fps - half:
            out.append(f)
            n = int((f["t"] - fr[0]["t"] + half) * fps) + 1
    return out


def replay(frames: list, rec) -> tuple:
    """Frames {t, present, world, vis} in arrival order -> (TracedLiveReps after finish, summary message)."""
    sess, nr = Session(rec), TracedLiveReps(rec)
    sess.start("auto", None, "webcam", set_id=1)
    sess.go()
    for f in frames:
        t, p = float(f["t"]), bool(f["present"])
        w = np.array(f["world"], np.float32) if p else None
        v = np.array(f["vis"], np.float32) if p else None
        nr.note_frame(sess.on_pose(t, PoseResult(p, NO_IMG, v, w), 1))
        jobs = nr.add_frame(t, p, w, v)
        job = sess.begin_predict(t)
        if job is not None:
            nr.expect_prediction(t)
            out = None if job["snap"] is None else sess.stream.compute(job["snap"])
            nr.add_prediction(t, out, sess.end_predict(job, out))
        for j in jobs:
            nr.add_features(*nr.compute(j))
    summ = sess.summary()
    nr.finish()
    return nr, summ


def rep_rows(tr: dict) -> list:
    """One row per counted rep; swing = range of the clearer elbow angle between start and end."""
    t = np.array(tr["angles"]["t"])
    el = {k: np.array([np.nan if x is None else x for x in v], float) for k, v in tr["angles"]["signals"].items()
          if k.endswith("_elbow")}
    out = []
    for r in tr["new"]["reps"]:
        m = (t >= r["t_start"] - 0.05) & (t <= r["t_end"] + 0.05)
        sw = [float(np.nanmax(a[m]) - np.nanmin(a[m])) for a in el.values() if np.isfinite(a[m]).sum() >= 3]
        out.append({"start": r["t_start"], "peak": r["t_peak"], "end": r["t_end"], "prominence": r["confidence"],
                    "elbow_swing_deg": max(sw) if sw else None})
    return out


def unmatched(a: list, b: list) -> list:
    """Reps of a without a partner in b (nearest free peak within MATCH_S)."""
    free = [r["peak"] for r in b]
    out = []
    for r in a:
        near = min(free, key=lambda x: abs(x - r["peak"]), default=None)
        if near is not None and abs(near - r["peak"]) <= MATCH_S:
            free.remove(near)
        else:
            out.append(r)
    return out


def video_frames(path: Path, workers: int) -> tuple:
    from export_trace import check_allowed, poses_from_video
    check_allowed(str(path))
    fps, present, world, _, vis = poses_from_video(path, workers, None)
    return fps, [{"t": i / fps, "present": bool(p), "world": world[i], "vis": vis[i]} for i, p in enumerate(present)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--trace", type=Path)
    ap.add_argument("--fps", type=float, nargs="*", default=[], help="rates to thin to (none = as recorded)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=4, help="MediaPipe landmarkers")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    if a.video:
        own, frames = video_frames(a.video, a.workers)
    else:
        doc = json.loads(a.trace.read_text(encoding="utf-8"))
        own, frames = doc["fps"]["mean"], doc["frames"]
        print(f"live run: new {doc['new']['count']}, old {(doc['summary'] or {}).get('reps')}")
        for f in frames:
            f["world"] = None if f["world"] is None else [[np.nan if x is None else x for x in r] for r in f["world"]]
    for f in a.fps:
        if f > own * 1.02:
            ap.error(f"the recording has {own:.1f} fps; it cannot be replayed at {f:g}")

    from demo_app.backend.recognizer import Recognizer
    rec = Recognizer(mode="final_b1", device=a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for f in a.fps or [None]:
        name = "asis" if f is None else f"{f:g}"
        nr, summ = replay(frames if f is None or f >= own * 0.98 else thin(frames, f), rec)
        tr = nr.trace(summ)
        path = a.out / f"{(a.video or a.trace).stem}_replay_{name}.json"
        path.write_text(json.dumps(tr), encoding="utf-8")
        runs[name] = rep_rows(tr)
        n = tr["new"]
        print(f"\n== {name} fps (actual {tr['fps']['mean']:.1f}): new {n['count']} (method A {n['count_a']}, fallback "
              f"{n['fallback']}), old {summ['reps']} ({summ['exercise']})  -> {path}")
        print("  #   start    peak     end   prom  elbow swing")
        for i, r in enumerate(runs[name], 1):
            sw = "-" if r["elbow_swing_deg"] is None else f"{r['elbow_swing_deg']:.0f} deg"
            print(f"{i:3d} {r['start']:7.2f} {r['peak']:7.2f} {r['end']:7.2f}   {r['prominence']:.2f}  {sw}")
    for x in runs:
        for y in runs:
            if x != y:
                extra = ", ".join(f"{r['peak']:.2f}" for r in unmatched(runs[x], runs[y])) or "none"
                print(f"\nreps at {x} fps without a partner at {y} fps (peak time): {extra}")


if __name__ == "__main__":
    main()
