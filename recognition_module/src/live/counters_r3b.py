"""Stage 11 R3b additions to method A (rule: results/stage_11_reps/R3B_RULE.md, commit 5075f07).

    PerClassPeriodicityCounter   A with its own prom_frac for some recognised labels
    angle_fallback_count         peaks of the main moving joint angle over a whole clip (used when A counted 0 or 1)

The constants are fixed by the rule (section 3); only prom_frac per class and fb_prom_frac are tuned.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src.live.contracts import SetEvent
from src.live.counters import PeriodicityCounter
from src.live.periodicity import PERIOD_MIN_S
from src.research.skeleton_layout import MP

FALLBACK_MAX_A = 1          # the fallback runs when A's clip total is <= this
MIN_VIS = 0.5
MIN_VALID_SHARE = 0.5
MIN_VALID_FRAMES = 8
GRID_FPS = 30.0
SMOOTH_S = 0.3
MIN_RANGE_DEG = 20.0

TRIPLETS = {"elbow": ("shoulder", "elbow", "wrist"), "shoulder": ("hip", "shoulder", "elbow"),
            "hip": ("shoulder", "hip", "knee"), "knee": ("hip", "knee", "ankle")}


class PerClassPeriodicityCounter(PeriodicityCounter):
    """Method A; prom_frac follows the recognised set label, prom_frac itself is the default."""

    def __init__(self, class_prom: dict, **kw):
        super().__init__(source="feature", **kw)
        self.class_prom, self.default_prom = dict(class_prom), self.prom_frac

    def start(self, set_event: SetEvent, history: list) -> None:
        self.relabel(set_event.label)
        super().start(set_event, history)

    def relabel(self, label) -> None:
        self.prom_frac = self.class_prom.get(label, self.default_prom)


def _arr(x, fill) -> np.ndarray:
    a = np.array(x, dtype=object)
    return np.where(a == None, fill, a).astype(float)           # noqa: E711


def _angles(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    ok = (nu > 1e-9) & (nv > 1e-9)
    cos = np.full(len(u), np.nan)
    cos[ok] = (u[ok] * v[ok]).sum(1) / (nu[ok] * nv[ok])
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def angle_signals(frames: list):
    """-> (times of the frames with a body, {signal name: angle in degrees, NaN where not valid})."""
    fr = [f for f in frames if f.get("present") and f.get("world") is not None and f.get("vis") is not None]
    if not fr:
        return np.zeros(0), {}
    t = np.array([float(f["t"]) for f in fr])
    W = np.stack([_arr(f["world"], np.nan) for f in fr])
    V = np.stack([_arr(f["vis"], 0.0) for f in fr])
    out = {}

    def add(name, idx, u, v):
        a = _angles(u, v)
        a[(V[:, idx] < MIN_VIS).any(1)] = np.nan
        out[name] = a

    for side in ("left", "right"):
        for joint, names in TRIPLETS.items():
            i, j, k = (MP[f"{side}_{n}"] for n in names)
            add(f"{side}_{joint}", [i, j, k], W[:, i] - W[:, j], W[:, k] - W[:, j])
    ls, rs, le, re = (MP[n] for n in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow"))
    add("upper_arms", [ls, rs, le, re], W[:, le] - W[:, ls], W[:, re] - W[:, rs])
    return t, out


def main_signal(frames: list):
    """The usable angle with the largest p5-p95 range -> (name, range, smoothed 30 fps signal) or None."""
    t, sig = angle_signals(frames)
    best = None
    for name, a in sig.items():
        ok = np.isfinite(a)
        if ok.sum() < MIN_VALID_FRAMES or ok.mean() < MIN_VALID_SHARE:
            continue
        tv, first = np.unique(t[ok], return_index=True)
        grid = np.arange(tv[0], tv[-1] + 1e-9, 1 / GRID_FPS)
        y = np.interp(grid, tv, a[ok][first])
        w = int(round(SMOOTH_S * GRID_FPS))
        y = np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
        rng = float(np.percentile(y, 95) - np.percentile(y, 5))
        if best is None or rng > best[1]:
            best = (name, rng, y)
    return best


def count_peaks(y: np.ndarray, rng: float, prom_frac: float) -> int:
    dist = int(round(PERIOD_MIN_S * GRID_FPS))
    return max(len(find_peaks(s, prominence=prom_frac * rng, distance=dist)[0]) for s in (y, -y))


def angle_fallback_count(frames: list, prom_frac: float) -> int:
    m = main_signal(frames)
    if m is None or m[1] < MIN_RANGE_DEG:
        return 0
    return count_peaks(m[2], m[1], prom_frac)
