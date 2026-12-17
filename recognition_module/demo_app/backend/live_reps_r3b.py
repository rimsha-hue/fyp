"""Demo flag COACH_REPS_R3B=1 (default off): the frozen rep counter (method A + R3b fallback, final_b1 models) live on
the /test page, next to the old angle counter. For trying it out; it is frozen for TRIMMED CLIPS only
(results/stage_11_reps/r3b/README.md) and has no guard against false reps on idle video.

One run (Start .. Stop) = one clip. Same steps as the offline evaluation (scripts/export_trace.export,
eval_reps.tracker_events + simulate, eval_reps_r3b), fed incrementally:
  feature window every 4 grid frames -> set tracker -> method A, the count while running;
  at Stop, if A counted 0 or 1 in the whole run: max(A, peaks of the main moving joint angle over the whole run).
Features are the plain (unmirrored) pass only, as offline, so the mirrored pass is skipped.

COACH_REPS_GATE=1 (default off, needs COACH_REPS_R3B=1) adds the 5 s movement gate after the frozen counter. It failed
its dev rule; demo-only exception: results/stage_11_reps/R3B_GATE_DEMO_EXCEPTION.md. "count" is then the gated count;
count_a stays method A's own.

Threads: every method runs on the event loop except compute(), which only reads its snapshot.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from demo_app.backend import REPO
from demo_app.backend.recognizer import Recognizer, StreamRecognizer
from demo_app.backend.settings import demo_config
from export_trace import live_clip                      # scripts/ is on sys.path through recognizer.py
from src.live.contracts import FeatureSample, RecognitionEvent
from src.live.counters_r3b import FALLBACK_MAX_A, PerClassPeriodicityCounter, angle_fallback_count
from src.live.movement_guard import GATE_S, MovementGate, moved, rep_swing
from src.live.set_tracker import SetTracker

FROZEN = REPO / "results/stage_11_reps/r3b/frozen_config.json"
FEAT_EVERY = 4                # grid frames between feature windows (one GCN step), as in the traces
HISTORY_S = 10.0              # a set starts at most 8 s before it opens
IDLE_WAIT_S = 1.5             # idle end: time for a rep to be confirmed after its peak (95 % within 1.2 s on dev)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def flag_on() -> bool:
    return _on("COACH_REPS_R3B")


def gate_on() -> bool:
    return flag_on() and _on("COACH_REPS_GATE")


@torch.no_grad()
def plain_features(rec: Recognizer, x: torch.Tensor) -> np.ndarray:
    """(C, T') of one window = the features of Recognizer.logits(return_features=True)."""
    x = x[None].float().to(rec.device)
    return (sum(net(x)[1].mean(dim=(3, 4)) for net in rec.nets) / len(rec.nets)).cpu().numpy()[0]


def as_traced(msg):
    """Values rounded as in the trace files. The counter was tuned and frozen on them, and it analyses every 4/30 s =
    exactly the feature spacing, so unrounded times make it skip or keep different analyses."""
    return type(msg).from_json(msg.to_json())


class LiveRepsR3b:
    counter_cls = PerClassPeriodicityCounter       # the debug export swaps in a traced one (rep_trace.py)

    def __init__(self, rec: Recognizer):
        s = json.loads(FROZEN.read_text(encoding="utf-8"))["setting"]
        self.rec = rec
        self.cfg = {"class_prom": {k: v for k, v in s["prom_frac"].items() if k != "other"},
                    "prom_frac": s["prom_frac"]["other"], "buffer_s": s["buffer_s"], "smooth_frac": s["smooth_frac"]}
        self.fb_prom = s["fb_prom_frac"]
        self.threshold = float(demo_config()["ui"]["threshold"])        # frozen; not the page's slider
        self.buf = StreamRecognizer(rec)                                # used as the rolling frame buffer only
        self.frames: list = []                                          # whole run, for the fallback
        self.next_te = None
        self.last_feat_t = self.feat_done_t = -np.inf
        self.feats: list = []                                           # computed, not yet released
        self.recs: list = []
        self.pending_recs: set = set()
        self.tracker = SetTracker(rec.classes)
        self.history: list = []
        self.counter = None
        self.count_a = 0
        self.gate = MovementGate() if gate_on() else None
        self.judged: list = []                  # gate: one entry per rep of method A
        self.idle_ended = False
        self.label = None
        self.sent = self.state()                # last state the page was told (app.py)

    # ---------------------------------------------------------------- inputs
    def add_frame(self, t: float, present: bool, world, vis) -> list:
        """-> snapshots of the feature windows that are due (give each to compute, then add_features)."""
        self.buf.add(t, present, world, vis)
        self.frames.append({"type": "frame", "t": t, "present": bool(present), "world": world, "vis": vis})
        if self.next_te is None:
            self.next_te = t + self.rec.win / self.rec.target_fps
        out = []
        while self.next_te <= t + 1e-9:
            b = self.buf
            out.append((self.next_te, SimpleNamespace(rec=b.rec, ts=list(b.ts), present=list(b.present),
                                                      world=list(b.world), n_grid=b.n_grid, max_gap=b.max_gap)))
            self.next_te += FEAT_EVERY / self.rec.target_fps
        return out

    def compute(self, job) -> tuple:
        te, snap = job
        clip, _ = live_clip(snap, te)
        xw = None if clip is None else self.rec.last_window(clip)
        return te, None if xw is None else plain_features(self.rec, xw)

    def add_features(self, te: float, F) -> None:
        rec = self.rec
        if F is not None:
            r = rec.win / F.shape[1]
            for k in range(F.shape[1]):
                tk = te - (rec.win - 1 - (r * k + (r - 1) / 2)) / rec.target_fps
                if tk > self.last_feat_t + 1e-6:
                    self.feats.append(as_traced(FeatureSample(t=tk, feat=F[:, k], model_version=rec.model_version)))
                    self.last_feat_t = tk
        self.feat_done_t = te
        self._release()

    def expect_prediction(self, t: float) -> None:
        self.pending_recs.add(t)

    def add_prediction(self, t: float, res: dict | None, st: dict | None) -> None:
        """res = StreamRecognizer.compute output (None while warming), st = the voted state."""
        rec = self.rec
        self.pending_recs.discard(t)
        win = (t - (rec.win - 1) / rec.target_fps, t)
        if res is None or st is None:
            ev = RecognitionEvent(t=t, window=win, status="warming", model_version=rec.model_version)
        elif res.get("contradicted"):           # motion_check: the movement rules the label out, so it must not name the set
            ev = RecognitionEvent(t=t, window=win, status="uncertain", model_version=rec.model_version)
        elif res["status"] == "ok":
            ev = RecognitionEvent(t=t, window=win, status="ok" if st["conf"] >= self.threshold else "uncertain",
                                  raw_label=st["raw"], probs=res["p"], voted_label=st["label"], voted_conf=st["conf"],
                                  stable=bool(st["stable"]), model_version=rec.model_version)
        else:
            ev = RecognitionEvent(t=t, window=win, status=res["status"], model_version=rec.model_version)
        self.recs.append(as_traced(ev))
        self.recs.sort(key=lambda r: r.t)
        self._release()

    # -------------------------------------------------- tracker + counter, in time order
    def _release(self, everything: bool = False) -> None:
        """A feature is used once every earlier prediction has arrived."""
        limit = np.inf if everything else min(self.pending_recs, default=np.inf)
        while self.feats and self.feats[0].t < limit:
            s = self.feats.pop(0)
            self._recognitions(s.t)
            self.tracker.add_feature(s)
            self.history = [h for h in self.history if h.t >= s.t - HISTORY_S] + [s]
            if self.counter is not None:
                self._count(self.counter.step([s]))

    def _recognitions(self, t: float) -> None:
        while self.recs and self.recs[0].t <= t + 1e-9:
            for e in self.tracker.update(self.recs.pop(0)):
                self._event(e)

    def _count(self, reps: list) -> None:
        self.count_a += len(reps)
        if self.gate is not None:
            for r in reps:
                sw = rep_swing(self.frames, r.t_start, r.t_end)
                self.judged.append({"t_peak": r.t_peak, "joint": sw and sw[0], "swing_deg": sw and round(sw[1], 1),
                                    "big": moved(sw), "counted": self.gate.accept(r.t_peak, sw)})

    def idle_end(self) -> bool:
        """True once: the set had a big rep and none has come for 5 s (+ the time a rep needs to be confirmed)."""
        g = self.gate
        if g is None or self.idle_ended or g.last_big_t is None or self.feat_done_t - g.last_big_t <= GATE_S + IDLE_WAIT_S:
            return False
        self.idle_ended = True
        return True

    def _event(self, e) -> None:
        if e.kind == "open":
            self.counter = self.counter_cls(**self.cfg)
            self.counter.start(e, [h for h in self.history if h.t >= e.t_start - 1e-9])
            self._count(self.counter.step([]))
        elif e.kind == "relabel" and self.counter is not None:
            self.counter.relabel(e.label)
        elif e.kind == "close" and self.counter is not None:
            self._count(self.counter.close())
            self.counter = None
        self.label = e.label

    # --------------------------------------------------------------- outputs
    def _counted(self) -> int:
        return self.count_a if self.gate is None else sum(j["counted"] for j in self.judged)

    def state(self) -> dict:
        return {"count": self._counted(), "set_open": self.counter is not None, "label": self.label, "final": False}

    def finish(self) -> dict:
        """End of the run: the frozen count. Call once, after all add_* calls."""
        self._release(everything=True)
        self._recognitions(np.inf)
        if self.frames:
            for e in self.tracker.finish(max(f["t"] for f in self.frames)):
                self._event(e)
        fb = None
        if self.count_a <= FALLBACK_MAX_A:
            fb = angle_fallback_count(sorted(self.frames, key=lambda f: f["t"]), self.fb_prom)
        gated = {} if self.gate is None else {"count_r3b": max(self.count_a, fb or 0), "gate": self.judged,
                                              "idle_end": self.idle_ended}
        return {**gated, "count": max(self._counted(), fb or 0), "count_a": self.count_a, "fallback": fb, "set_open": False,
                "sets": self.tracker.set_id, "label": self.label, "final": True}
