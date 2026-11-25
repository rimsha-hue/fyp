"""Person crop for a second MediaPipe pass (pure functions; no I/O).

Given the per-frame person box of an earlier pass, build a smoothed square crop with a
margin, run the pose model on the crop, and map the landmarks back to the original frame.

Coordinates: frame boxes in pixels; MediaPipe image landmarks normalized to the image they
were run on (x by width, y by height, z on the x scale).
"""
from __future__ import annotations

import numpy as np


def landmark_boxes(img_xy: np.ndarray, present: np.ndarray, W: int, H: int) -> np.ndarray:
    """Per frame (cx, cy, w, h) in pixels from normalized landmarks (T, J, 2); NaN if absent."""
    T = len(img_xy)
    out = np.full((T, 4), np.nan, np.float64)
    if present.any():
        p = img_xy[present] * [W, H]
        lo, hi = p.min(1), p.max(1)
        out[present] = np.c_[(lo + hi) / 2, hi - lo]
    return out


def fill_gaps(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN frames per column; ends held at the nearest value."""
    x = x.copy()
    t = np.arange(len(x))
    for c in range(x.shape[1]):
        ok = np.isfinite(x[:, c])
        if ok.any():
            x[:, c] = np.interp(t, t[ok], x[ok, c])
    return x


def _rolling(x: np.ndarray, k: int, fn) -> np.ndarray:
    if k <= 1 or len(x) < 2:
        return x.copy()
    r = k // 2
    pad = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack([fn(pad[i:i + k], axis=0) for i in range(len(x))])


def smooth_boxes(boxes: np.ndarray, median_k: int = 15, mean_k: int = 9) -> np.ndarray:
    """Gap-filled, rolling median (outlier frames) then rolling mean (steadiness)."""
    b = fill_gaps(boxes)
    if not np.isfinite(b).all():
        raise ValueError("no frame with a person box")
    return _rolling(_rolling(b, median_k, np.median), mean_k, np.mean)


def square_crop(box: np.ndarray, margin: float = 0.25) -> tuple[float, float, float]:
    """Square crop (x0, y0, side) around (cx, cy, w, h): side = (1 + 2*margin) * max(w, h),
    so the person fills ~1/(1+2*margin) of the crop height (0.25 -> ~67 %)."""
    cx, cy, w, h = box
    s = (1 + 2 * margin) * max(w, h, 1.0)
    return cx - s / 2, cy - s / 2, s


def cut(frame: np.ndarray, x0: float, y0: float, s: float, out_size: int) -> np.ndarray:
    """Crop (x0, y0, s) from frame, padding outside the frame with black, resized to out_size."""
    import cv2

    H, W = frame.shape[:2]
    xa, ya, xb, yb = int(round(x0)), int(round(y0)), int(round(x0 + s)), int(round(y0 + s))
    pl, pt, pr, pb = max(0, -xa), max(0, -ya), max(0, xb - W), max(0, yb - H)
    sub = frame[max(ya, 0):min(yb, H), max(xa, 0):min(xb, W)]
    sub = cv2.copyMakeBorder(sub, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(sub, (out_size, out_size),
                      interpolation=cv2.INTER_CUBIC if sub.shape[0] < out_size else cv2.INTER_AREA)


def to_frame(xyz: np.ndarray, x0: float, y0: float, s: float, W: int, H: int) -> np.ndarray:
    """Crop-normalized landmarks (J, 3) -> frame-normalized (x by W, y by H, z on the x scale).
    Uses the rounded integer crop actually cut by `cut`."""
    xa, ya = round(x0), round(y0)
    s_int = round(x0 + s) - xa
    out = np.empty_like(xyz, dtype=np.float64)
    out[:, 0] = (xa + xyz[:, 0] * s_int) / W
    out[:, 1] = (ya + xyz[:, 1] * s_int) / H
    out[:, 2] = xyz[:, 2] * s_int / W
    return out


def pick_pose(crop_xy: list[np.ndarray]) -> int:
    """Index of the detected pose whose landmark-box centre is nearest the crop centre."""
    d = [np.linalg.norm((p.min(0) + p.max(0)) / 2 - 0.5) for p in crop_xy]
    return int(np.argmin(d))
