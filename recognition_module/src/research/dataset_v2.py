"""Stage 3/4 dataset: cached preprocessed clips -> sliding-window samples.

Per clip (cached as .npz, keyed by a hash of the config):
  v2 JSONs -> person selection + quality gate (bad frames become missing)
  -> body-only layout -> gap filling -> smoothing -> 30 fps -> normalise
  -> velocity / bones + mask
Per sample: one window (I=3 branches J/V/B, C=4 channels xyz+mask, T, V, M=1),
mirror augmentation on training windows only. Optional training-only
augmentation (AugConfig, all off by default): joint noise / joint dropout
(velocity and bones are then recomputed from the augmented joints) and a
random rotation about the vertical axis + scale (applied to all branches).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.research.preprocess import PreprocessConfig, mirror, preprocess_clip
from src.research.quality import QualityConfig, TrackConfig, gate_clip
from src.research.skeleton_layout import MP, BodyLayout
from src.research.windows import cut, window_starts

LOWER_WORDS = ("hip", "knee", "ankle", "heel", "foot")
# (33,) bool: MediaPipe hips, knees, ankles, heels, feet (mid_hip is the mean of the hips)
LOWER_MP = np.zeros(33, bool)
LOWER_MP[[i for n, i in MP.items() if any(w in n for w in LOWER_WORDS)]] = True


@dataclass
class DataConfig:
    skeletons_root: str = "data/processed/skeletons_v2"
    source: str = "world"                 # "world" | "image"
    # defaults = first honest baseline (pose[0], no gate); the others are ablations
    use_quality_gate: bool = False
    selection: str = "pose0"              # "pose0" | "tracks"
    pre: PreprocessConfig = field(default_factory=lambda: PreprocessConfig(target_fps=30.0))
    quality: QualityConfig = field(default_factory=QualityConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    cache_version: int = 2                # bump when clip-building logic changes
    # joints with MediaPipe visibility below this are hidden (0 + masked in J/V/B); 0 = off
    vis_threshold: float = 0.0
    # which joints the visibility rule may hide: "lower" = hips/knees/ankles/heels/feet only
    # (upper body never hidden), "all" = every joint
    vis_scope: str = "lower"

    def key(self) -> str:
        d = asdict(self)
        d["pre"].pop("fps")               # per-clip value, set from metadata
        if not d["vis_threshold"]:
            d.pop("vis_threshold")        # off: same key as before the fields existed
            d.pop("vis_scope")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def build_clip(name: str, fps: float, cfg: DataConfig, repo: Path) -> dict:
    g = gate_clip(repo / cfg.skeletons_root / name, cfg.quality, selection=cfg.selection,
                  track_cfg=cfg.track)
    keep = g["ok"] if cfg.use_quality_gate else g["present"]
    src = g["world"] if cfg.source == "world" else np.concatenate(
        [g["img"], np.zeros(g["img"].shape[:2] + (1,), np.float32)], -1)
    x = src.copy()
    x[~keep] = np.nan
    if cfg.use_quality_gate:
        x[~g["joint_ok"]] = np.nan                 # masked joints (e.g. off-screen lower body)
    pre = PreprocessConfig(**{**asdict(cfg.pre), "fps": fps})
    hide = None
    if cfg.vis_threshold:
        hide = keep[:, None] & (np.nan_to_num(g["vis"], nan=0.0) < cfg.vis_threshold)
        if cfg.vis_scope == "lower":
            hide &= LOWER_MP[None, :]
        elif cfg.vis_scope != "all":
            raise ValueError(cfg.vis_scope)
    out = preprocess_clip(x, keep, pre, hide33=hide)
    reasons = {k: int(v.sum()) for k, v in g["reasons"].items()}
    return {"joints": out["joints"], "velocity": out["velocity"], "bones": out["bones"],
            "mask": out["mask"], "joint_mask": out["joint_mask"],
            "velocity_mask": out["velocity_mask"], "bone_mask": out["bone_mask"],
            "frames_src": len(keep), "present_src": int(g["present"].sum()),
            "kept_src": int(keep.sum()),
            "lower_masked_src": int(g["lower_masked"].sum()) if cfg.use_quality_gate else 0,
            "gate_reasons": json.dumps(reasons),
            "normalise_info": json.dumps(out["normalise_info"])}


def load_or_build(names, fps_of: dict, cfg: DataConfig, repo: Path, cache_root: Path,
                  log=print) -> dict:
    cache = cache_root / cfg.key()
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    clips = {}
    for i, n in enumerate(names):
        f = cache / (n.replace("/", "__") + ".npz")
        if not f.exists():
            np.savez_compressed(f, **build_clip(n, fps_of.get(n, 30.0), cfg, repo))
            if i % 50 == 0:
                log(f"  cached {i + 1}/{len(names)} clips")
        z = np.load(f)
        clips[n] = {k: z[k] for k in z.files}
    return clips


@dataclass
class AugConfig:
    """Training-only augmentation; every default = off (current behaviour).
    joint_noise: std of Gaussian noise added to present joints, in normalised
        units (the clip is centred and divided by its body scale).
    joint_drop: probability that a present joint is dropped in a frame (set to
        0 and masked, like a missing joint).
    rotate_deg: rotation about the vertical (y) axis, uniform in +/- this many
        degrees (meaningful for world coordinates; image coordinates have z = 0).
    scale: uniform scale factor in [1 - scale, 1 + scale].
    lower_drop_p: for windows whose label is in lower_drop_labels, probability of
        zeroing and masking every hip / knee / ankle / heel / foot joint for the whole
        window (and every velocity / bone that uses one)."""
    joint_noise: float = 0.0
    joint_drop: float = 0.0
    rotate_deg: float = 0.0
    scale: float = 0.0
    lower_drop_p: float = 0.0
    lower_drop_labels: tuple = ()

    def any_joint(self) -> bool:
        return self.joint_noise > 0 or self.joint_drop > 0


def joint_noise_drop(joints: np.ndarray, joint_mask: np.ndarray, layout: BodyLayout,
                     rng: np.random.Generator, noise: float = 0.0, drop: float = 0.0):
    """joints (T, V, 3), joint_mask (T, V) bool. Adds noise to present joints,
    drops joints, then recomputes velocity / bones and their masks exactly as
    preprocess_clip defines them (velocity is 0 at the first window frame).
    Returns ([joints, velocity, bones], [joint_mask, velocity_mask, bone_mask])."""
    m = joint_mask.astype(bool).copy()
    j = joints.astype(np.float32).copy()
    if noise > 0:
        j = j + rng.normal(0.0, noise, j.shape).astype(np.float32) * m[..., None]
    if drop > 0:
        m &= rng.random(m.shape) >= drop
    j[~m] = 0.0
    vm = np.zeros_like(m)
    vm[1:] = m[1:] & m[:-1]
    vel = np.zeros_like(j)
    vel[1:] = np.where(vm[1:, :, None], j[1:] - j[:-1], 0.0)
    bm = m & m[:, layout.parent]
    bones = np.where(bm[..., None], layout.bones(j), 0.0).astype(np.float32)
    return [j, vel, bones], [m, vm, bm]


def lower_body_idx(layout: BodyLayout) -> np.ndarray:
    return np.array([i for i, n in enumerate(layout.names) if any(w in n for w in LOWER_WORDS)])


def drop_lower_body(branches: list, masks: list, layout: BodyLayout):
    """Zero and mask the lower-body joints for the whole window: their joint and
    velocity entries, and every bone whose joint or parent is a lower-body joint.
    Everything else is left exactly as it was."""
    low = np.zeros(len(layout.names), bool)
    low[lower_body_idx(layout)] = True
    bone_low = low | low[layout.parent]
    j, v, b = (x.copy() for x in branches)
    jm, vm, bm = (m.copy() for m in masks)
    j[:, low], v[:, low], b[:, bone_low] = 0.0, 0.0, 0.0
    jm[:, low], vm[:, low], bm[:, bone_low] = 0.0, 0.0, 0.0
    return [j, v, b], [jm, vm, bm]


def rotate_scale(branches: list, rng: np.random.Generator, rotate_deg: float = 0.0,
                 scale: float = 0.0, vertical_axis: int = 1) -> list:
    """Same random rotation about the vertical axis and scale for every branch
    (all are linear in the joint positions; zeros stay zero)."""
    th = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg)) if rotate_deg > 0 else 0.0
    s = rng.uniform(1 - scale, 1 + scale) if scale > 0 else 1.0
    a, b = [ax for ax in range(3) if ax != vertical_axis]
    c, si = np.cos(th), np.sin(th)
    out = []
    for x in branches:
        y = x.copy()
        y[..., a] = s * (c * x[..., a] + si * x[..., b])
        y[..., b] = s * (-si * x[..., a] + c * x[..., b])
        y[..., vertical_axis] = s * x[..., vertical_axis]
        out.append(y.astype(np.float32))
    return out


class WindowDataset(Dataset):
    def __init__(self, clips: dict, names: list[str], labels: dict, layout: BodyLayout,
                 win: int = 60, stride: int = 15, min_present: float = 0.5,
                 max_windows: int | None = 20, train: bool = False, mirror_p: float = 0.5,
                 seed: int = 0, aug: AugConfig | None = None):
        self.clips, self.layout, self.win = clips, layout, win
        self.train, self.mirror_p = train, mirror_p
        self.aug = aug or AugConfig()
        self.rng = np.random.default_rng(seed)
        self.names = list(names)
        self.items = []                    # (clip index, start)
        self.dropped_clips = []
        for ci, n in enumerate(self.names):
            st = window_starts(len(clips[n]["mask"]), win, stride, clips[n]["mask"],
                               min_present, max_windows)
            if not st:
                self.dropped_clips.append(n)
            self.items += [(ci, s) for s in st]
        self.labels = np.array([labels[self.names[ci]] for ci, _ in self.items])
        self.clip_of_item = np.array([ci for ci, _ in self.items])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ci, s = self.items[i]
        c = self.clips[self.names[ci]]
        branches = [cut(c[k], s, self.win) for k in ("joints", "velocity", "bones")]
        masks = [cut(c[k].astype(np.float32), s, self.win)          # (T, V) per joint
                 for k in ("joint_mask", "velocity_mask", "bone_mask")]
        if (self.train and self.aug.lower_drop_p > 0
                and int(self.labels[i]) in self.aug.lower_drop_labels
                and self.rng.random() < self.aug.lower_drop_p):
            branches, masks = drop_lower_body(branches, masks, self.layout)
        if self.train and self.aug.any_joint():
            branches, masks = joint_noise_drop(branches[0], masks[0] > 0, self.layout,
                                               self.rng, self.aug.joint_noise,
                                               self.aug.joint_drop)
            masks = [m.astype(np.float32) for m in masks]
        if self.train and self.rng.random() < self.mirror_p:
            branches = [mirror(b, self.layout) for b in branches]
            masks = [m[:, self.layout.mirror_perm] for m in masks]  # swap L/R masks too
        if self.train and (self.aug.rotate_deg > 0 or self.aug.scale > 0):
            branches = rotate_scale(branches, self.rng, self.aug.rotate_deg, self.aug.scale)
        x = np.stack([np.concatenate([b, m[..., None]], -1)
                      for b, m in zip(branches, masks)])            # (3, T, V, 4)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)[..., None]))
        return x, int(self.labels[i]), ci
