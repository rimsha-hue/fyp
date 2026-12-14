"""Set tracker (Stage 11 R2): RecognitionEvents + the periodicity of the GCN features -> SetEvents.

Rules = PLAN.md addendum 1, A1.2 (fixed, not tuned, shared by every counter):
  periodicity P   on the last 8 s of FeatureSamples (src/live/periodicity.periodicity_score); high >= 0.5,
                  gone < 0.3
  open            (a) P high on every recognition event of the last 2 s, or
                  (b) the same confident label 3 times in a row (status "ok") AND P >= 0.3 now
                  (b) alone used to open sets on idle starts recognised as "deadlift" (R1); it no longer can.
  set start       latest of: open time - 8 s, end of the previous set, last not_moving / no_body event,
                  first frame with a body
  close           not moving 5 s, no body 3 s, or P < 0.3 for 4 s
  label           argmax of the mean probs of ok/uncertain events since the set start; a change of joint group
                  closes the set and opens a new one (start = now), a change within the group relabels it

    tr = SetTracker(classes)
    tr.add_feature(feature_sample)          # every FeatureSample
    events = tr.update(recognition_event)   # every RecognitionEvent -> [SetEvent]
    events = tr.finish(t_last)              # end of the stream: close an open set
"""
from __future__ import annotations

from collections import deque

import numpy as np

from src.live.contracts import FeatureSample, RecognitionEvent, SetEvent
from src.live.periodicity import periodicity_score

PER_WINDOW_S = 8.0
P_HIGH = 0.5
P_GONE = 0.3
HIGH_FOR_S = 2.0
SAME_LABEL_N = 3
LOOKBACK_S = 8.0
CLOSE_NOT_MOVING_S = 5.0
CLOSE_NO_BODY_S = 3.0
CLOSE_P_GONE_S = 4.0

JOINT_GROUP = {   # vertex joint of the reps.yaml angle
    "barbell_biceps_curl": "elbow", "tricep_pushdown": "elbow", "push_up": "elbow", "tricep_dips": "elbow",
    "pull_up": "elbow", "squat": "lower", "deadlift": "lower", "leg_raises": "lower",
    "lateral_raise": "shoulder", "chest_fly_machine": "shoulder",
}


class SetTracker:
    def __init__(self, classes: list, label_needs_periodicity: bool = True):
        """label_needs_periodicity=False = the note's original open rule (b) (ablation only)."""
        self.classes = list(classes)
        self.label_needs_periodicity = label_needs_periodicity
        self.feats: deque = deque()             # (t, feat)
        self.recs: deque = deque()              # (t, status, label, probs, P)
        self.first_body_t = None
        self.last_rest_t = -np.inf               # last not_moving / no_body event
        self.last_close_t = -np.inf
        self.set_id = 0
        self.open = False
        self.t_start = None
        self.label = None
        self.dt = 4 / 30
        self.p = 0.0

    # ------------------------------------------------------------------ inputs
    def add_feature(self, fs: FeatureSample):
        self.feats.append((fs.t, np.asarray(fs.feat, float)))
        if self.first_body_t is None:
            self.first_body_t = fs.t - 2.0       # a feature needs a 2 s window with a body
        while self.feats and self.feats[0][0] < fs.t - max(PER_WINDOW_S, LOOKBACK_S) - 1:
            self.feats.popleft()

    def periodicity(self, t: float) -> float:
        X = [f for tf, f in self.feats if t - PER_WINDOW_S < tf <= t]
        return periodicity_score(np.array(X), self.dt) if len(X) >= 8 else 0.0

    # ------------------------------------------------------------------ helpers
    def _since(self, t: float, cond) -> bool:
        """cond true on every recognition event of the last `t` seconds (and the history covers them)."""
        if not self.recs:
            return False
        now = self.recs[-1][0]
        if self.recs[0][0] > now - t + 1e-6:
            return False
        return all(cond(r) for r in self.recs if r[0] > now - t + 1e-6)

    def _mean_label(self, t0: float):
        P = [r[3] for r in self.recs if r[0] >= t0 - 1e-6 and r[3] is not None]
        if not P:
            return None, 0.0
        m = np.mean(np.stack(P), 0)
        k = int(np.argmax(m))
        return self.classes[k], float(m[k])

    def _open(self, t: float, reason: str, t_start: float | None = None) -> SetEvent:
        if t_start is None:
            cands = [t - LOOKBACK_S, self.last_close_t, self.last_rest_t]
            if self.first_body_t is not None:
                cands.append(self.first_body_t)
            t_start = max(cands)
        self.set_id += 1
        self.open, self.t_start = True, float(t_start)
        self.label, conf = self._mean_label(self.t_start)
        return SetEvent(kind="open", set_id=self.set_id, t=t, label=self.label, label_conf=conf,
                        t_start=self.t_start, reason=reason, periodicity=self.p)

    def _close(self, t: float, reason: str) -> SetEvent:
        self.open = False
        self.last_close_t = t
        _, conf = self._mean_label(self.t_start)
        return SetEvent(kind="close", set_id=self.set_id, t=t, label=self.label, label_conf=conf,
                        t_start=self.t_start, reason=reason, periodicity=self.p)

    # ------------------------------------------------------------------ main
    def update(self, ev: RecognitionEvent) -> list:
        t = ev.t
        self.p = self.periodicity(t)
        probs = None if ev.probs is None or ev.status not in ("ok", "uncertain") else np.asarray(ev.probs, float)
        self.recs.append((t, ev.status, ev.voted_label, probs, self.p))
        while self.recs and self.recs[0][0] < t - 60:
            self.recs.popleft()
        if ev.status in ("not_moving", "no_body"):
            self.last_rest_t = t
        if ev.status != "no_body" and self.first_body_t is None:
            self.first_body_t = ev.window[0]
        out = []
        if self.open:
            if self._since(CLOSE_NOT_MOVING_S, lambda r: r[1] == "not_moving"):
                out.append(self._close(t, "not_moving"))
            elif self._since(CLOSE_NO_BODY_S, lambda r: r[1] == "no_body"):
                out.append(self._close(t, "no_body"))
            elif self._since(CLOSE_P_GONE_S, lambda r: r[4] < P_GONE):
                out.append(self._close(t, "periodicity_gone"))
            else:
                new, conf = self._mean_label(self.t_start)
                if new is not None and new != self.label:
                    if self.label is not None and JOINT_GROUP.get(new) != JOINT_GROUP.get(self.label):
                        out.append(self._close(t, "label_change"))
                        out.append(self._open(t, "label_change", t_start=t))
                    else:
                        self.label = new
                        out.append(SetEvent(kind="relabel", set_id=self.set_id, t=t, label=new, label_conf=conf,
                                            t_start=self.t_start, reason="label_refined", periodicity=self.p))
            return out
        last = list(self.recs)[-SAME_LABEL_N:]
        same_label = (len(last) == SAME_LABEL_N and all(r[1] == "ok" for r in last)
                      and len({r[2] for r in last}) == 1)
        if self._since(HIGH_FOR_S, lambda r: r[4] >= P_HIGH):
            out.append(self._open(t, "periodicity"))
        elif same_label and (self.p >= P_GONE or not self.label_needs_periodicity):
            out.append(self._open(t, "label+periodicity" if self.label_needs_periodicity else "label"))
        return out

    def finish(self, t: float) -> list:
        return [self._close(t, "end_of_stream")] if self.open else []
