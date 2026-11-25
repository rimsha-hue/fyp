"""Stage 3 preprocessing: one code path for training, evaluation and live use.

Order (each step is a separate function so it can be ablated):
  load (world or image coords, NaN for missing frames)
  -> body-only layout
  -> gap handling (short gaps interpolated, long gaps stay missing + mask)
  -> smoothing (Savitzky-Golay or One-Euro, per contiguous valid segment)
  -> optional constant-fps resampling (so velocity is per real time)
  -> normalisation (mid-hip centre, clip-level torso scale)
  -> velocity (computed AFTER normalisation; zero across missing frames)
  -> optional left/right mirror augmentation

Missing frames are never zero-filled inside the pipeline; NaN is replaced by 0
only at the very end, together with a mask channel the model can see.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.research.skeleton_layout import BodyLayout, MP

MP_NAMES = sorted(MP, key=MP.get)  # only for documentation
OBSERVED, INTERPOLATED, MISSING = 0, 1, 2


# ------------------------------------------------------------------ loading
def load_clip(video_dir: Path, source: str = "world"):
    """Read per-frame MediaPipe JSONs (v1 or v2) of one clip.

    source: "world" (pose_world_landmarks, metres, hip-centred) or "image"
    (normalised x/y in [0,1], relative z).
    Returns x (T,33,3) with NaN for frames without a pose, visibility (T,33),
    valid (T,) bool."""
    from src.pipeline.extract_frame_skeletons import LANDMARK_NAMES

    key = {"world": "world_joints", "image": "joints"}[source]
    files = sorted(Path(video_dir).glob("frame_*.json"))
    T = len(files)
    x = np.full((T, 33, 3), np.nan, np.float32)
    vis = np.zeros((T, 33), np.float32)
    valid = np.zeros(T, bool)
    for t, f in enumerate(files):
        d = json.loads(f.read_text(encoding="utf-8"))
        joints = d.get(key) or {}
        if d.get("has_pose") and len(joints) == 33:
            x[t] = [[joints[n]["x"], joints[n]["y"], joints[n]["z"]] for n in LANDMARK_NAMES]
            img = d.get("joints") or joints
            vis[t] = [img[n].get("visibility", 0.0) for n in LANDMARK_NAMES]
            valid[t] = True
    return x, vis, valid


# ------------------------------------------------------------ gap handling
def segments(valid: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of True."""
    v = np.concatenate([[False], valid.astype(bool), [False]])
    d = np.diff(v.astype(np.int8))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def fill_gaps(y: np.ndarray, valid: np.ndarray, max_gap: int = 5):
    """Linearly interpolate interior gaps of <= max_gap frames.

    y: (T, V, C) with NaN on missing frames. Leading/trailing gaps and longer
    gaps stay NaN. Returns (y_filled, status) with status per frame in
    {OBSERVED, INTERPOLATED, MISSING}."""
    y = y.copy()
    T = len(valid)
    status = np.where(valid, OBSERVED, MISSING).astype(np.int8)
    idx = np.where(valid)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            w = (np.arange(1, gap + 1) / (gap + 1))[:, None, None]
            y[a + 1:b] = (1 - w) * y[a] + w * y[b]
            status[a + 1:b] = INTERPOLATED
    assert len(status) == T
    return y, status


# ---------------------------------------------------------------- smoothing
def _joint_present(y: np.ndarray, present: np.ndarray) -> np.ndarray:
    """(T, V) bool: frame present and that joint's coordinates finite."""
    return present[:, None] & np.isfinite(y).all(-1)


def savgol(y: np.ndarray, present: np.ndarray, window: int = 7, order: int = 2):
    """Savitzky-Golay along time, per joint, on each contiguous run where that
    joint is present (masked joints never leak NaN into neighbours).
    Runs shorter than the window are left unchanged."""
    from scipy.signal import savgol_filter

    out = y.copy()
    jp = _joint_present(y, present)
    for v in range(y.shape[1]):
        for a, b in segments(jp[:, v]):
            n = b - a
            w = min(window, n if n % 2 == 1 else n - 1)
            if w > order and w >= 3:
                out[a:b, v] = savgol_filter(y[a:b, v], w, order, axis=0)
    return out


class OneEuro:
    """One-Euro filter (Casiez et al., CHI 2012) for (V, C) samples."""

    def __init__(self, freq: float, min_cutoff: float = 1.0, beta: float = 0.0,
                 d_cutoff: float = 1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = freq, min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = None

    @staticmethod
    def _alpha(cutoff, freq):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * freq)

    def reset(self):
        self.x_prev = self.dx_prev = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev, self.dx_prev = x.copy(), np.zeros_like(x)
            return x.copy()
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, self.freq)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev = x_hat, dx_hat
        return x_hat


def one_euro(y: np.ndarray, present: np.ndarray, freq: float = 30.0,
             min_cutoff: float = 1.0, beta: float = 0.0):
    """Causal One-Euro smoothing (usable live), per joint, reset at every gap
    of that joint."""
    out = y.copy()
    jp = _joint_present(y, present)
    for v in range(y.shape[1]):
        f = OneEuro(freq, min_cutoff, beta)
        for a, b in segments(jp[:, v]):
            f.reset()
            for t in range(a, b):
                out[t, v] = f(y[t, v])
    return out


# ------------------------------------------------------------ normalisation
def normalise(y: np.ndarray, layout: BodyLayout, present: np.ndarray,
              min_hip_frames: int = 5):
    """Centre each frame and scale by one clip-level length.

    Normal case: centre = mid_hip; scale = median torso length (mid_hip ->
    mid_shoulder) over frames where both are visible. Frames whose hips are
    masked (off-screen) use the fallback centre mid_shoulder + the clip's median
    shoulder->hip offset, so all frames share one coordinate frame.
    If fewer than min_hip_frames frames show both, the whole clip is centred on
    mid_shoulder and scaled by median shoulder width (a different unit; logged).
    Returns (y_norm, scale, info)."""
    T = len(y)
    c, neck = layout.center, layout.index("mid_shoulder")
    ls, rs = layout.index("left_shoulder"), layout.index("right_shoulder")
    fin = np.isfinite(y).all(-1)
    hip_ok, sh_ok = present & fin[:, c], present & fin[:, neck]
    both = hip_ok & sh_ok
    centre = np.full((T, y.shape[-1]), np.nan, np.float32)
    if both.sum() >= min_hip_frames:
        offset = np.median(y[both, c] - y[both, neck], axis=0)
        centre[hip_ok] = y[hip_ok, c]
        fb = sh_ok & ~hip_ok
        centre[fb] = y[fb, neck] + offset
        scale = float(np.median(np.linalg.norm(y[both, neck] - y[both, c], axis=-1)))
        info = {"centre": "mid_hip", "fallback_frames": int(fb.sum()), "scale_unit": "torso"}
    else:
        centre[sh_ok] = y[sh_ok, neck]
        w = np.linalg.norm(y[sh_ok, ls] - y[sh_ok, rs], axis=-1) if sh_ok.any() else np.array([])
        scale = float(np.median(w)) if w.size else 1.0
        info = {"centre": "mid_shoulder", "fallback_frames": int(sh_ok.sum()),
                "scale_unit": "shoulder_width"}
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return (y - centre[:, None, :]) / scale, scale, info


def velocity(y: np.ndarray, present: np.ndarray):
    """Frame difference of the (already normalised) sequence, per joint.
    vel[t, v] = y[t, v] - y[t-1, v]; zero (and masked) when that joint is
    missing in either frame. Returns (vel, ok (T, V))."""
    jp = _joint_present(y, present)
    vel = np.zeros_like(y)
    ok = np.zeros(jp.shape, bool)
    ok[1:] = jp[1:] & jp[:-1]
    d = y[1:] - y[:-1]
    vel[1:] = np.where(ok[1:, :, None], d, 0.0)
    return vel, ok


def mirror(y: np.ndarray, layout: BodyLayout, x_axis: int = 0) -> np.ndarray:
    """Left/right mirror: negate the x coordinate (about the mid-hip centre,
    so call it after normalise) and swap left/right joints."""
    out = y[..., layout.mirror_perm, :].copy()
    out[..., x_axis] = -out[..., x_axis]
    return out


# ------------------------------------------------------------------ driver
@dataclass
class PreprocessConfig:
    include_head: bool = True
    include_hands: bool = False
    max_gap: int = 5
    smoothing: str = "savgol"          # "none" | "savgol" | "one_euro"
    savgol_window: int = 7
    savgol_order: int = 2
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.0
    fps: float = 30.0                  # source fps (One-Euro and resampling)
    target_fps: float | None = None    # None = keep the source frame rate


def preprocess_clip(x33: np.ndarray, valid: np.ndarray, cfg: PreprocessConfig,
                    hide33: np.ndarray | None = None):
    """x33: (T,33,3) with NaN on missing frames and on masked joints. Returns a
    dict with joints / velocity / bones (T,V,3), status (T,), mask (T,) =
    frame present after gap filling, joint_mask (T,V) = joint usable,
    velocity_mask / bone_mask (T,V); NaN replaced by 0 only at the end.

    hide33: optional (T,33) bool, joints to hide (e.g. visibility < 0.5). The flag
    follows the same layout / gap filling / resampling as the joints (a virtual,
    interpolated or resampled joint is hidden if any source joint is hidden) and is
    applied AFTER normalisation, so the clip's centre and scale are unchanged; hidden
    joints are then 0 and masked in joints, velocity and bones."""
    layout = BodyLayout(cfg.include_head, cfg.include_hands)
    y = layout.from_mediapipe(x33)
    h = None
    if hide33 is not None:
        h = layout.from_mediapipe(hide33.astype(np.float32)[..., None])   # (T,V,1), >0 = hidden
        h, _ = fill_gaps(h, valid, cfg.max_gap)
    y, status = fill_gaps(y, valid, cfg.max_gap)
    present = status != MISSING
    if cfg.smoothing == "savgol":
        y = savgol(y, present, cfg.savgol_window, cfg.savgol_order)
    elif cfg.smoothing == "one_euro":
        y = one_euro(y, present, cfg.fps, cfg.one_euro_min_cutoff, cfg.one_euro_beta)
    elif cfg.smoothing != "none":
        raise ValueError(cfg.smoothing)
    if cfg.target_fps:
        from src.research.windows import resample_time
        arrs = {"y": y, "status": status} if h is None else {"y": y, "status": status, "h": h}
        r, present = resample_time(arrs, present, cfg.fps, cfg.target_fps)
        y, status = r["y"], np.where(present, r["status"], MISSING).astype(np.int8)
        h = r.get("h")
    y, scale, norm_info = normalise(y, layout, present)
    if h is not None:
        y[np.nan_to_num(h[..., 0], nan=0.0) > 0] = np.nan
    joint_mask = _joint_present(y, present)
    vel, vel_ok = velocity(y, present)
    bones = layout.bones(y)                       # NaN where joint or parent missing
    bone_mask = joint_mask & joint_mask[:, layout.parent]
    out = {"joints": y, "velocity": vel, "bones": bones}
    for k in out:
        out[k] = np.nan_to_num(out[k], nan=0.0).astype(np.float32)
    out.update(status=status, mask=present, joint_mask=joint_mask, velocity_mask=vel_ok,
               bone_mask=bone_mask, torso_scale=scale, normalise_info=norm_info,
               layout=layout)
    return out
