"""Debug export of one /test run with the COACH_REPS_R3B flag: why did the counter give this number?

TracedLiveReps is LiveRepsR3b plus notes; it changes no count (demo_app/tests/test_rep_trace.py). The trace is built
in memory, sent to the page on request and saved by the browser. It holds body landmarks, no images.

trace() ->
  fps        rate at which frames were processed: mean, median, longest gap, frames that arrived out of order
  new        final counts, sets, reps (start / peak / end / prominence as a share of the signal range)
  analyses   one entry per analysis of method A (every 4/30 s): the 6 s signal it looked at, the period it estimated,
             every peak it detected, and the reps it confirmed from them
  angles     joint angles per frame (the fallback's signals) and which one the fallback uses
  old        per frame: the old counter's raw angle, exercise and rep events
  frames     t, present, world, vis in ARRIVAL order; scripts/replay_rep_trace.py replays a run from them
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from demo_app.backend.live_reps_r3b import LiveRepsR3b
from src.live.contracts import jsonable
from src.live.counters import MIN_GAP_PERIODS
from src.live.counters_r3b import PerClassPeriodicityCounter, angle_signals, main_signal
from src.live.periodicity import period

VERSION = 1


class TracedCounter(PerClassPeriodicityCounter):
    """Method A that also keeps what every analysis saw. The count comes from the parent's _analyse, unchanged; the
    smoothed signal and the peaks are rebuilt afterwards with the parent's formulas, because it does not keep them."""

    def __init__(self, class_prom: dict, **kw):
        super().__init__(class_prom, **kw)
        self.analyses: list = []

    def _analyse(self, t_now: float) -> list:
        before = self.prev
        out = super()._analyse(t_now)
        if self.prev is before:                      # the parent stopped early: no period yet
            return out
        T, y = self.prev
        _, X = self.buf.window(t_now, self.buffer_s)
        dt = float(np.median(np.diff(T)))
        p = period(X, dt)
        w = max(1, int(round(self.smooth_frac * p / dt)))
        ys = np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
        rng = float(ys.max() - ys.min())
        if rng <= 1e-9:
            return out
        yy = self.polarity * ys
        peaks, props = find_peaks(yy, prominence=self.prom_frac * rng,
                                  distance=max(1, int(round(MIN_GAP_PERIODS * p / dt))))
        self.analyses.append({"t": t_now, "period_s": p, "prom_frac": self.prom_frac, "range": rng, "times": T,
                              "signal": yy, "peaks": [{"t": T[k], "prominence": pr / rng}
                                                      for k, pr in zip(peaks, props["prominences"])],
                              "confirmed": [r.rep_idx for r in out]})
        return out


class TracedLiveReps(LiveRepsR3b):
    counter_cls = TracedCounter

    def __init__(self, rec):
        super().__init__(rec)
        self.counters: list = []
        self.set_events: list = []
        self.recognitions: list = []
        self.old: list = []
        self.result: dict | None = None

    def _event(self, e) -> None:
        super()._event(e)
        self.set_events.append(e)
        if e.kind == "open":
            self.counters.append(self.counter)

    def _recognitions(self, t: float) -> None:
        before = list(self.recs)
        super()._recognitions(t)
        self.recognitions += before[:len(before) - len(self.recs)]

    def note_frame(self, msg: dict) -> None:
        """The old counter's side of one processed frame (the "frame" message of Session.on_pose)."""
        a = msg["angle"]
        self.old.append({"t": msg["t"], "angle": a and a["value"], "exercise": msg["rep_exercise"],
                         "rep": bool(msg["rep_event"]), "count": msg["reps"]})

    def finish(self) -> dict:
        self.result = super().finish()
        return self.result

    def reps(self) -> list:
        return [r for c in self.counters for r in c.reps]

    def trace(self, summary: dict | None = None) -> dict:
        """After finish(). summary = the run's summary message (old count, exercise)."""
        fr = self.frames
        by_t = sorted(fr, key=lambda f: f["t"])
        at, ang = angle_signals(by_t)
        main = main_signal(by_t)
        head = {"version": VERSION, "model_version": self.rec.model_version, "device": str(self.rec.device),
                "setting": {**self.cfg, "fb_prom_frac": self.fb_prom},
                "fps": fps_stats([f["t"] for f in fr]),
                "summary": None if summary is None else {k: v for k, v in summary.items() if k != "reps_new"},
                "new": {**(self.result or self.state()), "reps": [r.to_json() for r in self.reps()]},
                "sets": [e.to_json() for e in self.set_events],
                "recognitions": [{"t": r.t, "status": r.status, "raw": r.raw_label, "voted": r.voted_label,
                                  "conf": r.voted_conf} for r in self.recognitions],
                "analyses": [{"set_id": c.set_id, **a} for c in self.counters for a in c.analyses],
                "angles": {"t": at, "main": main and main[0], "main_range_deg": main and main[1], "signals": ang},
                "old": self.old}
        out = jsonable(head)
        # not rounded like the rest: the replay feeds these to the model
        out["frames"] = [{"t": float(f["t"]), "present": f["present"], "world": _exact(f["world"]),
                          "vis": _exact(f["vis"])} for f in fr]
        return out


def fps_stats(times: list) -> dict | None:
    """Capture times in arrival order -> the rate at which frames were processed."""
    ts = np.array(times, float)
    order = np.sort(ts)
    if len(ts) < 2 or order[-1] <= order[0]:
        return None
    dt = np.diff(order)
    return {"frames": len(ts), "seconds": order[-1] - order[0], "mean": (len(ts) - 1) / (order[-1] - order[0]),
            "median": 1 / float(np.median(dt)), "longest_gap_s": float(dt.max()),
            "out_of_order": int((np.diff(ts) < 0).sum())}


def _exact(a):
    """float32 array -> nested lists of the shortest decimals that read back as the same float32; NaN -> None."""
    if a is None:
        return None
    a = np.asarray(a, np.float32)
    x = np.where(np.isfinite(a), a.astype(str), "").tolist()
    num = lambda v: [num(r) for r in v] if isinstance(v, list) else float(v) if v else None      # noqa: E731
    return num(x)
