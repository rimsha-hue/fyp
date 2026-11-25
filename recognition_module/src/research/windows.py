"""Stage 4: constant-fps resampling and sliding windows.

Replaces "squeeze the whole clip to 300 then 150 frames + repeat the last
frame": every clip is first resampled to a common frame rate from its real fps
(so speed is comparable across clips), then cut into fixed-length windows.
Windows that are mostly missing are dropped; clips shorter than a window give
one window padded with mask = 0 (no frozen copies of the last frame).
"""
from __future__ import annotations

import numpy as np


def resample_time(arrs: dict, mask: np.ndarray, src_fps: float, dst_fps: float):
    """Resample (T, ...) arrays and the (T,) mask from src_fps to dst_fps.
    Linear interpolation between neighbouring frames when both are present,
    otherwise nearest frame; the output mask is True only where the source
    frames used were present."""
    T = len(mask)
    if T == 0 or abs(src_fps - dst_fps) < 1e-6:
        return {k: v.copy() for k, v in arrs.items()}, mask.copy()
    t_out = np.arange(0, (T - 1) / src_fps + 1e-9, 1.0 / dst_fps)
    pos = t_out * src_fps
    lo = np.clip(np.floor(pos).astype(int), 0, T - 1)
    hi = np.clip(lo + 1, 0, T - 1)
    w = (pos - lo).astype(np.float32)
    both = mask[lo] & mask[hi]
    nearest = np.where(w < 0.5, lo, hi)
    out = {}
    for k, v in arrs.items():
        wv = w.reshape((-1,) + (1,) * (v.ndim - 1))
        lin = (1 - wv) * v[lo] + wv * v[hi]
        out[k] = np.where(both.reshape(wv.shape), lin, v[nearest]).astype(v.dtype)
    m = np.where(both, True, mask[nearest])
    return out, m


def window_starts(T: int, win: int, stride: int, mask: np.ndarray | None = None,
                  min_present: float = 0.5, max_windows: int | None = None) -> list[int]:
    """Start indices of windows of length `win`. Short clips give [0].
    Windows with less than `min_present` present frames are dropped.
    If more than `max_windows` remain, an evenly spaced subset is kept
    (stops one long clip, e.g. plank_7, from dominating its class)."""
    if T <= win:
        starts = [0]
    else:
        starts = list(range(0, T - win + 1, stride))
        if starts[-1] != T - win:
            starts.append(T - win)
    if mask is not None:
        starts = [s for s in starts if mask[s:s + win].sum() >= min_present * min(win, T)]
    if max_windows and len(starts) > max_windows:
        keep = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
        starts = [starts[i] for i in keep]
    return starts


def cut(arr: np.ndarray, start: int, win: int) -> np.ndarray:
    """Window of length win from (T, ...) array; zero-padded at the end."""
    x = arr[start:start + win]
    if len(x) < win:
        x = np.concatenate([x, np.zeros((win - len(x),) + arr.shape[1:], arr.dtype)])
    return x
