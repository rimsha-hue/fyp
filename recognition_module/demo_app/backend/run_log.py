"""One JSON file per finished set of the main demo page: workdir/run_logs/ (not in git). Numbers and labels only, no
images and no landmarks. Written at Stop; the page's "Download log" button fetches it by name.

  fps          processed frames: mean, median, longest gap; frames.t = every capture time (s)
  detection    first movement, set open and the time between them (detection.py)
  predictions  every 0.5 s: t, status, voted label and confidence, this window's own label, votes stable, speed
  count        the number on the page: without half reps when the form check is on
  cycles       the shown counter (reps.old is null while it is on): every there-and-back movement with its size, and why it was not counted (null = off)
  reps         old = joint-angle counter; r3b = method A + fallback (null without COACH_REPS_R3B=1). With
               COACH_REPS_GATE=1 count is the gated count, count_r3b R3b's own, gate = every rep with its joint swing
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from demo_app.backend import REPO
from demo_app.backend.rep_trace import TracedLiveReps, fps_stats
from demo_app.backend.session import Session
from src.live.contracts import jsonable

DIR = REPO / "workdir/run_logs"
NAME = re.compile(r"run_[0-9]{8}_[0-9]{6}_[0-9]{6}_[a-z_]+\.json")


def build(sess: Session, summary: dict, nr: TracedLiveReps | None) -> dict:
    new = summary.get("reps_new")
    return jsonable({
        "version": 1, "saved": datetime.now().isoformat(timespec="seconds"),
        "exercise": summary["exercise"], "mode": sess.mode, "target": sess.target, "source": sess.source,
        "threshold": sess.threshold, "model_version": sess.rec.model_version, "device": str(sess.rec.device),
        "seconds": summary["seconds"], "fps": fps_stats([f[0] for f in sess.log_frames]),
        "detection": summary["detection"],
        "reps": {"old": None if sess.cycles_on else {"count": summary["reps"], "t": [f[0] for f in sess.log_frames if f[2]]},
                 "r3b": None if new is None or nr is None else {**{k: new[k] for k in ("count", "count_r3b", "count_a", "fallback", "sets",
                                                                         "idle_end", "gate") if k in new},
                                                  "reps": [{"start": r.t_start, "peak": r.t_peak, "end": r.t_end}
                                                           for r in nr.reps()]}},
        "count": summary["reps"],
        "curl": None if not summary.get("curl") else {k: v for k, v in summary["curl"].items() if k != "type"},
        "cycles": None if sess.cycle() is None else [
            {"start": r.start, "peak": r.peak, "end": r.end, "degrees": r.rise, "counted": r.ok, "why_not": r.why}
            for r in sess.cycle().all_reps],
        "predictions": sess.log_preds,
        "frames": {"t": [f[0] for f in sess.log_frames], "old_count": [f[1] for f in sess.log_frames]}})


def save(doc: dict, folder: Path | None = None) -> str:
    """-> file name."""
    folder = folder or DIR
    folder.mkdir(parents=True, exist_ok=True)
    name = f"run_{datetime.now():%Y%m%d_%H%M%S_%f}_{doc['exercise'] or 'not_recognised'}.json"
    (folder / name).write_text(json.dumps(doc, indent=1, allow_nan=False), encoding="utf-8")
    return name


def find(name: str) -> Path | None:
    """A saved log by name; anything that is not exactly a log file name is refused."""
    p = DIR / name
    return p if NAME.fullmatch(name) and p.is_file() else None
