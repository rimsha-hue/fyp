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
from demo_app.backend.form_hooks import FORM_SCORER, cycles_flag_on, form_flag_on
from demo_app.backend.pose import PoseResult
from demo_app.backend.recognizer import Recognizer, StreamRecognizer
from demo_app.backend.reps import RepCounter
from demo_app.backend.settings import demo_config, reps_config
from src.form_rules.curl import BASE, CurlSet, frame_row
from src.form_rules.engine import _load_rules
from src.form_rules.grade import cue_of, known_at
from src.inference import motion_check
from src.live.cycle_counter import LOOK_ALIKE, CycleCounter, config as cycles_config
from src.live.contracts import FormResult
from src.live.rep_shape import shape
from src.research.skeleton_layout import MP

FORM_SETS = tuple(_load_rules()["exercise"])      # exercises with per-rep grading, report and live panel: all 10
CUE_REPEAT_S = 5.0        # the same cue within this time is marked as a repeat (SRS FR-FB-06)
CUE_GAP_S = 1.0           # time one cue stays before the next one
SETTLED_S = 0.4          # the return is over when the joint has not gone further for this long
SWITCH_AFTER = 4          # auto mode: predictions in a row that must be sure of another exercise before the set changes to it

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
    cycles: dict = {}                 # exercise -> CycleCounter; empty = the earlier counters
    cycles_on = False
    low_t = 0.0
    last_cue_t, waiting = -1e9, []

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
        self.form_frames: list = []
        self.form_rep_idx = 0
        self.last_form = None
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
        self.locked = None                # exercise the form check is locked to for this set
        self.curl = CurlSet()
        self.curl_old: list = []          # old counter's rep end times (curl, non-R3b)
        self.curl_sent = None
        self.recent = motion_check.Recent()
        self.cycles_on = cycles_flag_on()
        # auto mode: all 10 count from the start, so the reps before the exercise was recognised are there when the set opens
        names = [self.target] if self.mode == "target" else self.classes
        self.cycles = {c: CycleCounter(c, trimmed=self.source == "upload") for c in names
                       if c in cycles_config()["exercises"]} if self.cycles_on else {}
        self.cycle_seen = 0
        self.other = (None, 0)            # auto mode: (another sure label, predictions in a row)
        self.told: dict = {}              # rep start -> (checks already shown, looked at its peak)
        self.last_cue_t, self.waiting, self.series_t = -1e9, [], -1e9
        self.cue_t: dict = {}             # cue id -> time it was last given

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
        if self.mode == "target":
            self.locked = self.target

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

    def assess_exercise(self) -> str | None:
        """Exercise the form check uses: the target, or the exercise locked when the set opened. Not the live label."""
        return self.target if self.mode == "target" else self.locked

    def lock(self, label) -> None:
        if self.mode == "auto" and self.locked is None and label:
            self.locked = label

    def cycle(self) -> CycleCounter | None:
        """The full-cycle counter of the exercise of this set (None: switched off, or exercise not known yet)."""
        return self.cycles.get(self.assess_exercise())

    def count(self) -> int:
        """The big number: movements over the full range. A half rep is shown on its own line and does not count (form check on)."""
        c = self.cycle()
        if c is None:
            return 0
        if not self.curl_active():
            return c.count
        self.grade_reps()
        return c.count - self.curl.counts()["partial"]

    def grade_reps(self) -> bool:
        """Bring the rep records up to date. True if anything changed."""
        c = self.cycle()
        if self.curl.exercise != self.assess_exercise():
            self.curl.exercise, self.curl._sig = self.assess_exercise(), None
        self.curl.arm = c.arm
        whole = [(r.start, r.peak, r.end, c.returned(r)) for r in c.reps if not r.cut]
        self.low_t = c.reps[-1].t_low if c.reps else 0.0
        return self.curl.set_reps(whole, c.count if c.count > len(whole) else None)

    def reps_state(self, final: bool = False) -> dict:
        """The fields of a "reps_new" message, from the full-cycle counter."""
        return {"count": self.count(), "set_open": self.detection.open_t is not None and not final,
                "label": self.assess_exercise(), "final": final}

    def shown_reps(self, r3b: dict) -> dict:
        """R3b's state with the count the page shows. R3b's own number stays next to it."""
        if not self.cycles_on:
            return r3b
        return {**r3b, "count": self.count(), "count_r3b": r3b["count"]}

    def switch(self, st: dict) -> None:
        """Auto mode: the set was opened with a wrong label, or the person changed exercise. The set follows the model once it
        is sure of another exercise several times in a row; until Stage 18 it kept its first label for good."""
        new = st.get("label") if st.get("stable") else None
        if self.mode != "auto" or self.locked is None or new in (None, self.locked):
            self.other = (None, 0)
            return
        self.other = (new, self.other[1] + 1 if self.other[0] == new else 1)
        if self.other[1] >= SWITCH_AFTER:
            self.locked, self.other = new, (None, 0)
            self.told, self.waiting, self.cycle_seen = {}, [], 0

    def next_cue(self, t: float) -> dict | None:
        """The next fault to show, as soon as it is certain: at the turn of the movement where possible, otherwise when the rep is
        counted or the joint is back at rest. Every fault of a rep in the report is given once. One at a time, by priority;
        "repeat" = the same cue within 5 s: show it, do not speak it again (SRS FR-FB-06)."""
        rules, c = _load_rules()["exercise"][self.curl.exercise], self.cycle()
        todo = []
        for i, r in enumerate(self.curl.records):
            key = r.get("start", r["idx"])
            last = i == len(self.curl.records) - 1
            back = t >= max(r["end"], self.low_t if last else 0.0) + SETTLED_S or (last and c is not None and c.rising()) or not last
            if t >= r["end"] + SETTLED_S or c is not None:
                todo.append((key, r["idx"], [k for k in r["failed"] if back or known_at(self.curl.exercise, rules[k]) != "return"]))
        now = None if c is None else c.past_peak()
        if now is not None and c.model_says(now) != "no":
            key = round(now.start, 2)
            if key not in self.told or not self.told[key][1]:
                self.told[key] = (self.told.get(key, (set(), False))[0], True)
                todo.append((key, len(self.curl.records) + 1, self.curl.peek(now.start, now.peak, now.end)))
        if t - self.last_cue_t < CUE_GAP_S:
            self.waiting = [x for x in todo if x[1] > len(self.curl.records)] or self.waiting      # a peek is made once: keep it
            return None
        for key, idx, failed in todo + self.waiting:
            told, peeked = self.told.setdefault(key, (set(), False))
            new = next((k for k in rules if k in failed and k not in told), None)
            if new is not None:
                told.add(new)
                again = t - self.cue_t.get(new, -1e9) < CUE_REPEAT_S
                self.cue_t[new] = self.last_cue_t = t
                return {**cue_of({"failed": [new]}, rules), "rep_idx": idx, "repeat": again}
        self.waiting = []
        return None

    def curl_active(self) -> bool:
        return form_flag_on() and self.assess_exercise() in FORM_SETS

    def curl_message(self, reps=None, final_count=None, series=True, force=False) -> dict | None:
        """Curl set state for the page, or None if nothing changed. reps = R3b rep tuples (start, peak, end);
        without it the old counter's rep events are used. Regrading replaces records, never adds."""
        if not self.curl_active():
            return None
        if self.curl.exercise != self.assess_exercise():
            self.curl.exercise, self.curl._sig = self.assess_exercise(), None      # regrade with this exercise's rules
        if self.cycle() is not None:               # every rep has its own start, peak and end
            self.grade_reps()
            return self._curl_out(self.curl.reps, self.curl.final_count, series, force)
        if reps is None:
            prev, reps = self.go_t if self.go_t is not None else 0.0, []
            for t in self.curl_old:
                reps.append((prev, None, t))
                prev = t
        ot = self.detection.open_t                 # reps that ended before the set opened belong to the detection phase
        if ot is not None:
            kept = [r for r in reps if r[2] > ot]
            if final_count is not None:
                final_count = max(0, final_count - (len(reps) - len(kept)))
            reps = kept
        return self._curl_out(reps, final_count, series, force)

    def _curl_out(self, reps: list, final_count, series: bool, force: bool) -> dict | None:
        self.curl.set_reps(reps, final_count)
        if self.curl._sig == self.curl_sent and not force:
            return None
        self.curl_sent = self.curl._sig
        out = {"type": "curl", "set_id": self.set_id, **self.curl.snapshot(series)}
        c = self.cycle()
        if c is not None:
            out["refused"] = [{"start": round(r.start, 2), "end": round(r.end, 2), "why": r.why} for r in c.all_reps if not r.ok]
        return out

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
        for c in self.cycles.values():
            c.finish()
        if self.cycles and self.assess_exercise() is None and ex:
            self.locked = ex                       # a short set that never opened
        if self.cycle() is not None:
            ex = self.assess_exercise()
        return {"type": "summary", "set_id": self.set_id, "mode": self.mode, "exercise": ex,
                "reps": self.count() if self.cycle() is not None else self.counters[ex].count if ex in self.counters else 0,
                "detection": self.detection.report(),
                "curl": self.curl_message(final_count=self.counters[ex].count if ex in self.counters else 0, force=True),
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

        self.form_frames.append({
            "t": float(t),
            "present": bool(p.present),
            "world": None if not p.present or p.world is None else np.asarray(p.world, dtype=float),
            "img": None if not p.present or p.img is None else np.asarray(p.img, dtype=float),
            "vis": None if not p.present or p.vis is None else np.asarray(p.vis, dtype=float),
        })
        self.form_frames = [
            frame for frame in self.form_frames
            if float(frame["t"]) >= t - 30.0
        ]

        aspect = p.width / p.height if p.height else None
        row = frame_row(float(t), p.present, p.world, p.vis, p.img, aspect)      # derived numbers only
        self.recent.add(row[BASE:])
        if self.phase == "live":                         # kept from the start in case the lock comes later
            if form_flag_on():
                self.curl.rows.append(row)
            for c in self.cycles.values():
                c.add(row[BASE:])
        ex = self.exercise_now()
        angle, rep_event = None, False
        if p.present and ex in self.counters:
            rc = self.counters[ex]
            m = rc.measure(p.world, p.vis)
            if m is not None:
                angle = {"value": round(m["value"], 1), "idx": m["idx"],
                         "arc": rc.arc_joint is not None and m["idx"] is not None,
                         "exercise": ex}
                if self.phase == "live" and not self.cycles_on and self._counting_allowed(ex):
                    rep_event = rc.step(t, m["value"])
                    if rep_event:
                        if not self.tracker_opens:
                            self.curl_old.append(float(t))
                        self.form_rep_idx += 1
                        st = self.stream.state
                        status = st.get("status", "ok")
                        confidence = float(st.get("conf", 1.0))
                        start_t = max(self.go_t, t - 6.0) if self.go_t is not None else t - 6.0
                        rep_frames = [
                            frame for frame in self.form_frames
                            if start_t <= float(frame["t"]) <= t
                        ]
                        self.last_form = FORM_SCORER.score_rep(
                            set_id=self.set_id,
                            rep_idx=self.form_rep_idx,
                            exercise=ex,
                            frames=rep_frames,
                            recognition_status=status,
                            recognition_confidence=confidence,
                        )
        cyc, cue = self.cycle(), None
        if self.phase == "live" and cyc is not None:
            rep_event = cyc.count > self.cycle_seen      # also a half rep: it is graded and gets its cue
            self.cycle_seen = cyc.count
            ex = self.assess_exercise()
        span = (self.proc_times[-1] - self.proc_times[0]) if len(self.proc_times) > 1 else 0
        msg = {"type": "frame", "set_id": self.set_id, "t": t, "phase": self.phase,
               "full_body": fb,
               "pose": None if not p.present else {
                   "img": np.round(p.img, 4).tolist(), "vis": np.round(p.vis, 3).tolist()},
               # size of the image the points refer to, after EXIF rotation (clients map points with it)
               "img_size": [int(p.width), int(p.height)],
               "pose_fps": round((len(self.proc_times) - 1) / span, 1) if span > 0 else 0.0,
               "angle": angle, "rep_event": rep_event,
               "form": self.last_form if rep_event else None,
               "reps": self.count() if cyc is not None else 0 if self.cycles_on else self.counters[ex].count if ex in self.counters else 0,
               "rep_exercise": ex, "detect": self.detect_state(t)}
        if self.phase == "live" and cyc is not None and self.curl_active():
            chart = rep_event or t - self.series_t >= 1.0      # the curves once a second, the results at once
            cm = self.curl_message(series=chart)
            if cm is not None:
                self.series_t = t if chart else self.series_t
                msg["curl"] = cm
                if self.curl.records:
                    r = self.curl.records[-1]
                    form = FormResult(set_id=self.set_id, rep_idx=r["idx"], rules=[
                        (k, c["status"], c["value"]) for k, c in r["checks"].items() if not c["logged"]]).to_json()
                    if form != self.last_form:
                        self.last_form = msg["form"] = form
            cue = self.next_cue(t)
        elif rep_event and not self.tracker_opens and self.curl_active():
            msg["curl"] = self.curl_message()
        msg["cue"] = cue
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
        self.lock(d.label)
        rc = self.counters.get(d.label)
        return {"type": "set_open", "set_id": self.set_id, "t": d.open_t, "label": d.label,
                "reps": self.count() if self.cycles_on else rc.count if rc else 0, **d.report()}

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
        return {"set_id": self.set_id, "t": t, "snap": self.stream.snapshot(t), "rows": self.recent.until(t)}

    def compute(self, job: dict) -> dict | None:
        """The model, then the motion check. Reads only the job (runs in the worker thread)."""
        return motion_check.apply(self.stream.compute(job["snap"]), self.classes, job["rows"])

    def fits_target(self, rows: list) -> bool:
        """Squat and deadlift are mixed up by the model: no mismatch warning while the movement allows the selected one."""
        return len(rows) >= motion_check.MIN_ROWS and motion_check.check(self.target, shape(np.array(rows, float)))[0] == self.target

    def end_predict(self, job: dict, res: dict | None) -> dict | None:
        if job["set_id"] != self.set_id:           # a new set started meanwhile
            return None
        st = dict(self.stream.state if res is None else self.stream.apply(res, self.threshold))
        if self.phase == "live" and st.get("status") == "ok":
            self.raw_preds.append(st["raw"])
            self.voted_preds.append(None if st["not_sure"] else st["label"])
        if self.phase == "live" and st.get("status") == "not_moving":
            self.not_moving_preds += 1
        if self.phase == "live" and res is not None and res["status"] == "ok":
            probs = {} if res.get("contradicted") else dict(zip(self.classes, map(float, res["p"])))
            for c in self.cycles.values():
                c.add_prediction(job["t"], probs)
        if self.mode == "auto" and st.get("stable"):
            self.rep_class = st["label"]
        if self.phase == "live" and st.get("stable") and self.detection.open_t is not None:
            self.lock(st["label"])
        if self.phase == "live":
            self.switch(st)
        if self.phase == "live":
            ok = st.get("status") == "ok"
            self.log_preds.append({"t": job["t"], "status": "uncertain" if ok and st["not_sure"] else st.get("status"),
                                   "label": st.get("label"), "conf": st["conf"] if ok else None, "raw": st.get("raw"),
                                   "raw_conf": st.get("raw_p") if ok else None, "stable": bool(st.get("stable")),
                                   "speed": st.get("speed")})
        st["mismatch"] = (self.mode == "target" and st.get("status") == "ok" and
                          not st.get("not_sure") and st.get("label") != self.target and
                          not ({st.get("label"), self.target} == LOOK_ALIKE and self.fits_target(job.get("rows", []))))
        if self.cycles_on:                        # judged per finished rep (frame messages), not on half a movement
            st["form"] = self.last_form if form_flag_on() else None
            return st
        exercise = self.assess_exercise() or self.exercise_now()
        locked = self.assess_exercise() is not None
        live_frames = [
            frame for frame in getattr(self, "form_frames", [])
            if float(frame["t"]) >= float(job["t"]) - 6.0
            and float(frame["t"]) <= float(job["t"])
        ]
        if exercise is not None and (locked or st.get("status") == "ok"):
            st["form"] = FORM_SCORER.score_live(
                set_id=self.set_id,
                exercise=exercise,
                frames=live_frames,
                recognition_status="ok",
                recognition_confidence=float(st.get("conf", 1.0)) if not locked else 1.0,
            )
        else:
            st["form"] = None
        return st

    def maybe_predict(self, t: float) -> dict | None:
        """All three steps in the calling thread (tests, offline use)."""
        job = self.begin_predict(t)
        if job is None:
            return None
        res = None if job["snap"] is None else self.compute(job)
        return self.end_predict(job, res)
