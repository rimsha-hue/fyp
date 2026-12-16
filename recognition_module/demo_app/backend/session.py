"""One WebSocket connection = one session.

Phases: idle (camera preview, pose only) -> countdown (3-2-1, buffer warms up)
-> live (predictions are tallied, reps counted) -> ended (summary sent).
The timer, countdown and banners are shown by the browser; this class owns
everything computed from the pose stream.

Every 'start' carries a set_id chosen by the browser; every frame carries the
set_id it was captured for. Frames of an older set (still in flight when the
user restarted) are dropped, so their timestamps never reach the new set.
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque

import numpy as np

from demo_app.backend.detection import Detection
from demo_app.backend.form_hooks import FORM_SCORER
from demo_app.backend.pose import PoseResult
from demo_app.backend.recognizer import Recognizer, StreamRecognizer
from demo_app.backend.reps import RepCounter
from demo_app.backend.settings import demo_config, reps_config
from src.research.skeleton_layout import MP

# whole body visible: for each of these, at least one side visible (>= 0.5) and in frame
BODY_PARTS = ("shoulder", "hip", "knee", "ankle")
MODES = ("auto", "target")
SOURCES = ("webcam", "upload")


def full_body_visible(p: PoseResult, min_vis: float = 0.5) -> bool:
    if not p.present:
        return False
    for part in BODY_PARTS:
        ok = False
        for s in ("left", "right"):
            i = MP[f"{s}_{part}"]
            x, y = p.img[i]
            if p.vis[i] >= min_vis and -0.02 <= x <= 1.02 and -0.02 <= y <= 1.02:
                ok = True
        if not ok:
            return False
    return True


def parse_threshold(v) -> float:
    """Threshold from the client: a finite number in (0, 1]. ValueError otherwise."""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"threshold must be a number, got {v!r}")
    f = float(v)
    if not math.isfinite(f) or not 0.0 < f <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {v!r}")
    return f


class Session:
    def __init__(self, rec: Recognizer):
        self.rec = rec
        self.stream = StreamRecognizer(rec)
        self.detection = Detection(self.stream.still_thr, self.stream.still_vis)    # display + timing only
        self.classes = rec.classes
        self.threshold = float(demo_config()["ui"]["threshold"])
        self.mode, self.target, self.source = "auto", None, "webcam"
        self.phase = "idle"
        self.tracker_opens = False        # R3b: the set tracker says when the set opens, not the label alone
        self.set_id = 0
        self.counters = {c: RepCounter(c) for c in self.classes if c in reps_config()["classes"]}
        self.proc_times: deque = deque(maxlen=60)       # wall-clock completions -> pose fps
        self._reset_set()

    # -------------------------------------------------------------- control
    def _reset_set(self):
        self.go_t = None
        self.last_frame_t = None          # max timestamp of THIS set (summary time)
        self.raw_preds: list[str] = []
        self.voted_preds: list[str] = []
        self.not_moving_preds = 0
        self.detection.reset()
        self.log_frames: list = []        # run log, live frames: (t, old count, old rep just counted)
        self.log_preds: list = []
        for c in self.counters.values():
            c.count = 0
            c.reset_state()
        self.rep_class = None

    def start(self, mode: str, target: str | None, source: str, threshold=None,
              set_id: int = 0):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r} (expected one of {MODES})")
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r} (expected one of {SOURCES})")
        if mode == "target" and target not in self.classes:
            raise ValueError(f"unknown target {target!r}")
        thr = None if threshold is None else parse_threshold(threshold)
        self.mode, self.target, self.source = mode, (target if mode == "target" else None), source
        if thr is not None:
            self.threshold = thr
        self.set_id = int(set_id)
        self.stream.reset()
        self._reset_set()
        self.phase = "countdown"

    def set_threshold(self, v):
        self.threshold = parse_threshold(v)

    def go(self):
        self.phase = "live"
        self.go_t = None                     # set from the first live frame's timestamp

    def is_current(self, set_id: int | None) -> bool:
        return set_id is None or int(set_id) == self.set_id

    def exercise_now(self) -> str | None:
        """Class whose reps are counted / whose arc is drawn right now."""
        st = self.stream.state
        if self.mode == "target":
            return self.target
        return st.get("label") if st.get("stable") else self.rep_class

    def summary(self) -> dict:
        if self.mode == "target":
            ex = self.target
        else:
            sure = [p for p in self.voted_preds if p]
            ex = Counter(sure).most_common(1)[0][0] if sure else None
        n = len(self.raw_preds)
        agree = sum(p == ex for p in self.raw_preds) if ex else 0
        dur = (self.last_frame_t - self.go_t) if (self.go_t is not None and
                                                    self.last_frame_t is not None) else 0.0
        self.phase = "ended"
        return {"type": "summary", "set_id": self.set_id, "mode": self.mode, "exercise": ex,
                "reps": self.counters[ex].count if ex in self.counters else 0,
                "detection": self.detection.report(),
                "seconds": round(max(dur, 0.0), 1), "predictions": n,
                "pct_windows": round(100.0 * agree / n, 1) if n else None,
                "pct_basis": "target" if self.mode == "target" else "majority label",
                "not_sure_pct": round(100.0 * sum(1 for p in self.voted_preds if p is None)
                                      / max(len(self.voted_preds), 1), 1),
                # rule, not the model: share of live predictions that were "not moving"
                "not_moving_pct": round(100.0 * self.not_moving_preds
                                        / max(n + self.not_moving_preds, 1), 1)}

    # ---------------------------------------------------------------- frames
    def on_pose(self, t: float, p: PoseResult, set_id: int | None = None) -> dict | None:
        """Update buffer + reps with one processed frame; returns the per-frame
        message, or None if the frame belongs to an older set (dropped)."""
        if not self.is_current(set_id):
            return None
        now = time.perf_counter()
        self.proc_times.append(now)
        self.last_frame_t = t if self.last_frame_t is None else max(self.last_frame_t, t)
        if self.phase == "live" and self.go_t is None:
            self.go_t = t
        self.stream.add(t, p.present, p.world, p.vis)
        if self.phase == "live":
            self.detection.add(t, p.present, p.world, p.vis)
        fb = full_body_visible(p)

        ex = self.exercise_now()
        angle, rep_event = None, False
        if p.present and ex in self.counters:
            rc = self.counters[ex]
            m = rc.measure(p.world, p.vis)
            if m is not None:
                angle = {"value": round(m["value"], 1), "idx": m["idx"],
                         "arc": rc.arc_joint is not None and m["idx"] is not None,
                         "exercise": ex}
                if self.phase == "live" and self._counting_allowed(ex):
                    rep_event = rc.step(t, m["value"])
        span = (self.proc_times[-1] - self.proc_times[0]) if len(self.proc_times) > 1 else 0
        msg = {"type": "frame", "set_id": self.set_id, "t": t, "phase": self.phase,
               "full_body": fb,
               "pose": None if not p.present else {
                   "img": np.round(p.img, 4).tolist(), "vis": np.round(p.vis, 3).tolist()},
               # size of the image the points refer to, after EXIF rotation (clients map points with it)
               "img_size": [int(p.width), int(p.height)],
               "pose_fps": round((len(self.proc_times) - 1) / span, 1) if span > 0 else 0.0,
               "angle": angle, "rep_event": rep_event,
               "reps": self.counters[ex].count if ex in self.counters else 0,
               "rep_exercise": ex, "detect": self.detect_state(t)}
        if self.phase == "live":
            self.log_frames.append((t, msg["reps"], rep_event))
        return msg

    def detect_state(self, t: float) -> dict:
        """Progress to the set opening: half for the first window of data, half for the votes in a row."""
        st, need = self.stream, self.stream.stable_need
        warm = 0.0 if st.first_t is None else min(max((t - st.first_t) / (self.rec.win / self.rec.target_fps), 0.0), 1.0)
        votes = min(st.voted_run[1], need)
        done = self.detection.open_t is not None
        return {"open": done, "votes": votes, "need": need,
                "progress": 1.0 if done else min(round(0.5 * warm + 0.5 * votes / need, 2), 0.95)}

    def check_open(self, t: float) -> bool:
        """True once per set: the label is stable (the rule that lets the reps count, unchanged) in a live set."""
        st = self.stream.state
        if self.tracker_opens or self.phase != "live" or not st.get("stable") or (self.mode == "target" and st["label"] != self.target):
            return False
        return self.detection.open(t, st["label"])

    def open_message(self) -> dict:
        d = self.detection
        rc = self.counters.get(d.label)
        return {"type": "set_open", "set_id": self.set_id, "t": d.open_t, "label": d.label,
                "reps": rc.count if rc else 0, **d.report()}

    def _counting_allowed(self, ex: str) -> bool:
        st = self.stream.state
        ok = bool(st.get("stable")) and st.get("label") == ex
        if not ok:
            # paused: forget the half-done rep AND the smoothed signal, so samples
            # from before the pause are never mixed with samples after it
            self.counters[ex].reset_state()
            return False
        if self.mode == "auto":
            self.rep_class = ex
        return True

    # ----------------------------------------------------------- prediction
    # The app runs compute() in a per-session worker thread:
    #   job = begin_predict(t)            (event loop)
    #   res = stream.compute(job["snap"]) (worker; skipped when snap is None)
    #   st  = end_predict(job, res)       (event loop)
    def begin_predict(self, t: float) -> dict | None:
        if not self.stream.due(t):
            return None
        return {"set_id": self.set_id, "t": t, "snap": self.stream.snapshot(t)}

    def end_predict(self, job: dict, res: dict | None) -> dict | None:
        if job["set_id"] != self.set_id:           # a new set started meanwhile
            return None
        st = dict(self.stream.state if res is None else self.stream.apply(res, self.threshold))
        if self.phase == "live" and st.get("status") == "ok":
            self.raw_preds.append(st["raw"])
            self.voted_preds.append(None if st["not_sure"] else st["label"])
        if self.phase == "live" and st.get("status") == "not_moving":
            self.not_moving_preds += 1
        if self.mode == "auto" and st.get("stable"):
            self.rep_class = st["label"]
        if self.phase == "live":
            ok = st.get("status") == "ok"
            self.log_preds.append({"t": job["t"], "status": "uncertain" if ok and st["not_sure"] else st.get("status"),
                                   "label": st.get("label"), "conf": st["conf"] if ok else None, "raw": st.get("raw"),
                                   "raw_conf": st.get("raw_p") if ok else None, "stable": bool(st.get("stable")),
                                   "speed": st.get("speed")})
        st["mismatch"] = (self.mode == "target" and st.get("status") == "ok" and
                          not st.get("not_sure") and st.get("label") != self.target)
        st["form"] = FORM_SCORER.score(self.exercise_now(), None, None)   # hook, None for now
        return st

    def maybe_predict(self, t: float) -> dict | None:
        """All three steps in the calling thread (tests, offline use)."""
        job = self.begin_predict(t)
        if job is None:
            return None
        res = None if job["snap"] is None else self.stream.compute(job["snap"])
        return self.end_predict(job, res)
