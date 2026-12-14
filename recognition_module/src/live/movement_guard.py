"""Movement guard for the frozen R3b counter (rule: results/stage_11_reps/R3B_GUARD_RULE.md, commit c065623).

A rep that method A confirmed counts only if some joint angle really moved during it. R3b itself is not changed.
All numbers are fixed by the rule; MIN_RANGE_DEG (20), SMOOTH_S, GRID_FPS and MIN_VALID_SHARE are R3b's own.
"""
from __future__ import annotations

import numpy as np

from src.live.counters_r3b import GRID_FPS, MIN_RANGE_DEG, MIN_VALID_SHARE, SMOOTH_S, angle_signals

LEAD_S = 0.3                # frames used before the rep's start, for the smoothing
MIN_FRAMES = 3


def _has_body(f: dict) -> bool:
    return bool(f.get("present")) and f.get("world") is not None and f.get("vis") is not None


def rep_frames(frames: list, t_start: float, t_end: float) -> list:
    """Body frames in [t_start - LEAD_S, t_end] plus the nearest one on each side, in time order."""
    fr = sorted((f for f in frames if _has_body(f)), key=lambda f: f["t"])
    t = np.array([f["t"] for f in fr])
    lo = int(np.searchsorted(t, t_start - LEAD_S - 1e-9, side="left"))
    hi = int(np.searchsorted(t, t_end + 1e-9, side="right"))
    return fr[max(lo - 1, 0):hi + 1]


def rep_swing(frames: list, t_start: float, t_end: float):
    """-> (signal name, degrees) of the largest joint-angle swing between t_start and t_end; None if no signal is usable."""
    t, sig = angle_signals(rep_frames(frames, t_start, t_end))
    grid = t_start + np.arange(-int(round(LEAD_S * GRID_FPS)), int(np.floor((t_end - t_start) * GRID_FPS + 1e-6)) + 1) / GRID_FPS
    inside = grid >= t_start - 1e-9
    w = int(round(SMOOTH_S * GRID_FPS))
    best = None
    for name, a in sig.items():
        ok = np.isfinite(a)
        if ok.sum() < MIN_FRAMES or ok.mean() < MIN_VALID_SHARE:
            continue
        y = np.interp(grid, t[ok], a[ok])
        y = np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")[inside]
        swing = float(y.max() - y.min())
        if best is None or swing > best[1]:
            best = (name, swing)
    return best


def moved(swing) -> bool:
    return swing is not None and swing[1] >= MIN_RANGE_DEG


# ---------------------------------------------------------------- 5 s gate (rule: R3B_GATE_RULE.md)
GATE_S = 5.0


class MovementGate:
    """Small reps count only within GATE_S of the last rep that really moved. Feed method A's reps in confirmed order."""

    def __init__(self):
        self.last_big_t = None

    def accept(self, t_peak: float, swing) -> bool:
        if moved(swing):
            self.last_big_t = t_peak
            return True
        return self.is_open(t_peak)

    def is_open(self, t: float) -> bool:
        return self.last_big_t is not None and t - self.last_big_t <= GATE_S + 1e-9
