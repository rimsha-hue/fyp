"""Rep counters for Stage 11 (R2), all behind src/live/contracts.RepCounterBase.

    PeriodicityCounter(source="feature"|"skel", prom_frac, buffer_s, smooth_frac)   A / A-raw  (label-free)
    TWFinchCounter(source="feature"|"skel", level, buffer_s, min_phase_s)           B / B-raw  (label-free)
    AngleCounter(ema_alpha, prom_scale, min_period_s)                               D (needs the set label)

Samples are the trace dicts / contract objects: FeatureSample (A, B) or frame dicts with "t", "skel", "world",
"vis" (A-raw, B-raw, D). Every detail below is fixed by PLAN.md (section 1 and addendum 1, A1.4).
Each step() returns the RepEvents confirmed by the samples passed in.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from src.live.contracts import RepCounterBase, RepEvent, SetEvent
from src.live.periodicity import PERIOD_MIN_S, period, ssm

REPO = Path(__file__).resolve().parents[2]
ANALYSE_EVERY_S = 4 / 30        # A / A-raw: one analysis per GCN time step
SKEL_FPS = 30.0                 # A-raw / B-raw: skeleton resampled to the model grid rate
MIN_GAP_PERIODS = 0.6


def _get(s, k, default=None):
    return s.get(k, default) if isinstance(s, dict) else getattr(s, k, default)


def _kind(s) -> str:
    return _get(s, "type") or getattr(s, "TYPE", "")


class _VectorBuffer:
    """Time-stamped vectors of one source (GCN features or the 57-d skeleton at ~30 fps)."""

    def __init__(self, source: str):
        self.source = source
        self.t: list = []
        self.x: list = []

    def add(self, s) -> bool:
        k = _kind(s)
        if self.source == "feature" and k == "feature":
            self.t.append(float(_get(s, "t")))
            self.x.append(np.asarray(_get(s, "feat"), float))
            return True
        if self.source == "skel" and k == "frame":
            sk = _get(s, "skel")
            t = float(_get(s, "t"))
            if sk is None or (self.t and t < self.t[-1] + 1 / SKEL_FPS - 1e-6):
                return False
            a = np.array(sk, dtype=object).reshape(-1)
            a = np.where(a == None, np.nan, a).astype(float)    # noqa: E711
            self.t.append(t)
            self.x.append(a)
            return True
        return False

    def window(self, t_now: float, length: float):
        i = int(np.searchsorted(self.t, t_now - length, side="right"))
        T = np.array(self.t[i:])
        if len(T) == 0:
            return T, np.zeros((0, 0))
        X = np.array(self.x[i:])
        if np.isnan(X).any():
            mu = np.nanmean(X, 0)
            X = np.where(np.isnan(X), np.nan_to_num(mu)[None], X)
        return T, X

    def trim(self, t_keep: float):
        i = int(np.searchsorted(self.t, t_keep, side="left"))
        if i > 0:
            del self.t[:i], self.x[:i]


class PeriodicityCounter(RepCounterBase):
    """Method A (source="feature") / A-raw (source="skel"): self-similarity period + PC1 peaks."""

    def __init__(self, source="feature", prom_frac=0.35, buffer_s=8.0, smooth_frac=0.2):
        self.name = "A" if source == "feature" else "A-raw"
        self.source, self.prom_frac, self.buffer_s, self.smooth_frac = source, prom_frac, buffer_s, smooth_frac

    def start(self, set_event: SetEvent, history: list) -> None:
        self.set_id = set_event.set_id
        self.t_start = set_event.t_start
        self.buf = _VectorBuffer(self.source)
        self.reps: list = []
        self.last_peak_t = -np.inf
        self.last_end_t = set_event.t_start
        self.polarity = None
        self.prev = None                 # (times, signal) of the previous fit, for the PCA sign
        self.next_analysis = -np.inf
        self.pending: list = []
        self.pending += self._feed(history)

    def _feed(self, samples) -> list:
        out = []
        for s in samples:
            if self.buf.add(s):
                t = self.buf.t[-1]
                if t >= self.next_analysis:
                    self.next_analysis = t + ANALYSE_EVERY_S
                    out += self._analyse(t)
        return out

    def _analyse(self, t_now: float) -> list:
        T, X = self.buf.window(t_now, self.buffer_s)
        if len(T) < 8:
            return []
        dt = float(np.median(np.diff(T)))
        S = ssm(X)
        p = period(X, dt, S)
        if p is None:
            return []
        Z = X - X.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        y = Z @ vt[0]
        if self.prev is not None:                       # keep the PCA sign of the previous fit
            pt, py = self.prev
            common, ia, ib = np.intersect1d(np.round(T, 4), np.round(pt, 4), return_indices=True)
            if len(common) > 3 and np.dot(y[ia] - y[ia].mean(), py[ib] - py[ib].mean()) < 0:
                y = -y
        self.prev = (T, y)
        w = max(1, int(round(self.smooth_frac * p / dt)))
        ys = np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
        rng = float(ys.max() - ys.min())
        if rng <= 1e-9:
            return []
        if self.polarity is None:                       # sharper extremes = the side occupying less time
            mid = (ys.max() + ys.min()) / 2
            self.polarity = 1.0 if np.mean(ys > mid) <= 0.5 else -1.0
        yy = self.polarity * ys
        dist = max(1, int(round(MIN_GAP_PERIODS * p / dt)))
        peaks, props = find_peaks(yy, prominence=self.prom_frac * rng, distance=dist)
        out = []
        for j, k in enumerate(peaks):
            tp = float(T[k])
            if tp <= self.last_peak_t + MIN_GAP_PERIODS * p or tp < self.t_start:
                continue
            lo = int(np.searchsorted(T, max(self.last_peak_t, T[0]), side="left"))
            t_s = float(T[lo + int(np.argmin(yy[lo:k + 1]))]) if k >= lo else float(T[0])
            nxt = peaks[j + 1] if j + 1 < len(peaks) else len(yy)
            t_e = float(T[k + int(np.argmin(yy[k:nxt]))])
            self.last_peak_t = tp
            out.append(RepEvent(set_id=self.set_id, rep_idx=len(self.reps) + 1, t_start=max(t_s, self.t_start),
                                t_peak=tp, t_end=t_e, method=self.name,
                                confidence=float(props["prominences"][j] / rng)))
            self.reps.append(out[-1])
        self.buf.trim(t_now - max(self.buffer_s, 10.0) - 1)
        return out

    def step(self, samples: list) -> list:
        out, self.pending = self.pending, []
        return out + self._feed(samples)

    def close(self) -> list:
        out, self.pending = self.pending, []
        return out


class TWFinchCounter(RepCounterBase):
    """Method B (source="feature") / B-raw (source="skel"): official TW-FINCH phases -> completed cycles."""

    LEVELS = ("first", "second", "last")
    MIN_CYCLE_S = 0.8
    EVERY_S = 0.5

    def __init__(self, source="feature", level="last", buffer_s=8.0, min_phase_s=0.3):
        self.name = "B" if source == "feature" else "B-raw"
        assert level in self.LEVELS
        self.source, self.level, self.buffer_s, self.min_phase_s = source, level, buffer_s, min_phase_s
        sys.path.insert(0, str(REPO / "third_party/tw_finch"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from twfinch import FINCH                   # official code, unchanged
        self._finch = FINCH

    def start(self, set_event: SetEvent, history: list) -> None:
        self.set_id = set_event.set_id
        self.t_start = set_event.t_start
        self.buf = _VectorBuffer(self.source)
        self.reps: list = []
        self.last_end_t = -np.inf
        self.next_analysis = -np.inf
        self.pending = self._feed(history)

    def _feed(self, samples) -> list:
        out = []
        for s in samples:
            if self.buf.add(s):
                t = self.buf.t[-1]
                if t >= self.next_analysis:
                    self.next_analysis = t + self.EVERY_S
                    out += self._analyse(t)
        return out

    def _phases(self, T, lab):
        runs = []                                       # [label, t0, t1]
        for i, l in enumerate(lab):
            if runs and runs[-1][0] == l:
                runs[-1][2] = T[i]
            else:
                runs.append([l, T[i], T[i]])
        dt = float(np.median(np.diff(T))) if len(T) > 1 else 0.0
        merged = []
        for r in runs:                                  # short runs go into the previous run
            if merged and (r[2] - r[1] + dt) < self.min_phase_s:
                merged[-1][2] = r[2]
            elif merged and merged[-1][0] == r[0]:
                merged[-1][2] = r[2]
            else:
                merged.append(list(r))
        return merged

    def _analyse(self, t_now: float) -> list:
        T, X = self.buf.window(t_now, self.buffer_s)
        if len(T) < 8:
            return []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c, nc, _ = self._finch(X.astype(np.float32), tw_finch=True, verbose=False)
        c = np.asarray(c).reshape(len(T), -1)
        col = {"first": 0, "second": min(1, c.shape[1] - 1), "last": c.shape[1] - 1}[self.level]
        ph = self._phases(T, c[:, col])
        if len(ph) < 3:
            return []
        anchor_i = 0
        for i, (l, a, b) in enumerate(ph):
            if a - 1e-6 <= self.last_end_t <= b + 1e-6:
                anchor_i = i
        anchor = ph[anchor_i][0]
        out, seen_other, cyc_start = [], False, ph[anchor_i][1]
        for l, a, b in ph[anchor_i + 1:]:
            if l != anchor:
                seen_other = True
                continue
            if seen_other and a > self.last_end_t + 1e-6 and a - max(cyc_start, self.last_end_t) >= self.MIN_CYCLE_S \
                    and a >= self.t_start:
                t_s = max(cyc_start, self.t_start)
                out.append(RepEvent(set_id=self.set_id, rep_idx=len(self.reps) + 1, t_start=t_s,
                                    t_peak=(t_s + a) / 2, t_end=float(a), method=self.name, confidence=float("nan")))
                self.reps.append(out[-1])
                self.last_end_t = float(a)
            cyc_start, seen_other = a, False
        self.buf.trim(t_now - self.buffer_s - 1)
        return out

    def step(self, samples: list) -> list:
        out, self.pending = self.pending, []
        return out + self._feed(samples)

    def close(self) -> list:
        out, self.pending = self.pending, []
        return out


class AngleCounter(RepCounterBase):
    """Method D: demo_app/backend/reps.RepCounter (unchanged) with per-call config overrides."""

    name = "D"

    def __init__(self, ema_alpha=0.35, prom_scale=1.0, min_period_s=0.6):
        from demo_app.backend.settings import reps_config
        self.rc_cfg = reps_config()
        self.ema_alpha, self.prom_scale, self.min_period_s = ema_alpha, prom_scale, min_period_s

    def _make(self, label):
        from demo_app.backend.reps import RepCounter
        if label is None or label not in self.rc_cfg["classes"]:
            return None
        c = {**self.rc_cfg["defaults"], **self.rc_cfg["classes"][label]}
        c["ema_alpha"] = self.ema_alpha
        c["min_prominence"] = float(c["min_prominence"]) * self.prom_scale
        c["min_period_s"] = self.min_period_s
        return RepCounter(label, c)

    def start(self, set_event: SetEvent, history: list) -> None:
        self.set_id = set_event.set_id
        self.t_start = set_event.t_start
        self.rc = self._make(set_event.label)
        self.reps: list = []
        self.last_end = set_event.t_start
        self.peak_t = None
        self.pending = self._feed(history)

    def relabel(self, label: str):
        self.rc = self._make(label)
        self.peak_t = None

    def _feed(self, samples) -> list:
        out = []
        if self.rc is None:
            return out
        for s in samples:
            if _kind(s) != "frame" or not _get(s, "present"):
                continue
            w, v = _get(s, "world"), _get(s, "vis")
            if w is None or v is None:
                continue
            w = np.array(w, dtype=object)
            w = np.where(w == None, np.nan, w).astype(float)       # noqa: E711
            v = np.array(v, dtype=object)
            v = np.where(v == None, 0.0, v).astype(float)               # noqa: E711
            t = float(_get(s, "t"))
            m = self.rc.measure(w, v)
            if m is None:
                continue
            before = self.rc.peak
            done = self.rc.step(t, m["value"])
            if self.rc.phase == "active" and self.rc.peak != before:
                self.peak_t = t
            if done:
                out.append(RepEvent(set_id=self.set_id, rep_idx=len(self.reps) + 1, t_start=self.last_end,
                                    t_peak=self.peak_t if self.peak_t is not None else t, t_end=t, method="D"))
                self.reps.append(out[-1])
                self.last_end = t
        return out

    def step(self, samples: list) -> list:
        out, self.pending = self.pending, []
        return out + self._feed(samples)

    def close(self) -> list:
        out, self.pending = self.pending, []
        return out
