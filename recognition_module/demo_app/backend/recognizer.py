"""Exercise recognizer: the frozen final A2 models + the training preprocessing, reused.

Prediction rule = option (d) of Stage 6 (results/final_a2/README.md), applied to
each live window: logits of the window and its left/right mirror averaged
(scripts/eval_tta.mirror_batch, imported), then averaged over the two seed
models, in the same order as scripts/eval_tta.option_logits:
    mean over seeds of (plain + mirror) / 2.
Offline, (d) also uses every window of a clip (stride 1); live, a new window
ends every predict_every_s and the majority vote plays the role of the
clip-level average. Settings: demo_app/config/demo.yaml -> model.

Reused from the training code (imported, not rewritten):
  - src.research.preprocess.preprocess_clip / PreprocessConfig
  - src.research.dataset_v2.DataConfig (settings read from the run's
    run_config.json) and WindowDataset (window cutting + J/V/B + mask channels)
  - src.research.skeleton_layout.body_graph (V = 19 body layout)
  - src.model.create with the same arguments as scripts/train_research.py

Two entry points:
  - clip_from_pose0() + window_logits(): whole-clip path, identical to how
    training builds a clip (build_clip with source=world, selection=pose0, no
    quality gate) - used by the parity test and available for offline files.
  - StreamRecognizer: live path. Frames arrive with timestamps at whatever
    rate pose estimation manages; every predict_every_s the last
    buffer_seconds are put on a 30 fps grid, passed through the SAME
    preprocess_clip, and the last window (win frames) is classified.
    Predictions are smoothed by a majority vote over the last vote_size.

Known train/live difference (documented in the README): training normalises
and smooths over the whole clip; live does it over the rolling buffer.
"""
from __future__ import annotations

import os

import hashlib
import json
import sys
import time
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from demo_app.backend import REPO

if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))
from eval_tta import mirror_batch  # noqa: E402  (option (d) mirror, imported unchanged)
from demo_app.backend.settings import demo_config
from src import model as models
from src.research.dataset_v2 import DataConfig, WindowDataset
from src.research.preprocess import PreprocessConfig, preprocess_clip
from src.research.quality import QualityConfig, TrackConfig
from src.research.skeleton_layout import body_graph

CLIP_KEYS = ("joints", "velocity", "bones", "mask", "joint_mask", "velocity_mask",
             "bone_mask")
MODES = ("single", "final_a2", "final_b1")
NOBODY = -1                # vote of a window whose label the movement contradicts


def data_config_from_run(run: dict) -> DataConfig:
    dc = run["data_config"]
    cfg = DataConfig(skeletons_root=dc["skeletons_root"], source=dc["source"],
                     use_quality_gate=dc["use_quality_gate"], selection=dc["selection"],
                     pre=PreprocessConfig(**dc["pre"]), quality=QualityConfig(**dc["quality"]),
                     track=TrackConfig(**dc["track"]), cache_version=dc["cache_version"])
    if cfg.key() != run["cache_key"]:
        raise RuntimeError(f"rebuilt DataConfig key {cfg.key()} != run cache_key "
                           f"{run['cache_key']}: settings were not reproduced exactly")
    return cfg


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_config(mode: str | None = None) -> dict:
    """demo.yaml model block for `mode` ("single" | "final_a2" | "final_b1"; default model.mode, else
    "single"): the flat keys, overridden by the block named after the mode (if any)."""
    mc = demo_config()["model"]
    mode = mode or mc.get("mode", "single")
    if mode not in MODES:
        raise ValueError(f"model mode {mode!r} not in {MODES}")
    flat = {k: v for k, v in mc.items() if k not in MODES}
    return {**flat, **(mc.get(mode) or {}), "mode": mode}


class Recognizer:
    """Loads the checkpoint(s) and everything needed to reproduce their inputs.

    demo.yaml model block (resolved by model_config(mode)):
      mode         "single" (default) | "final_a2" | "final_b1" (keys of that block override)
      run_dir      folder holding the checkpoints and run configs
      checkpoints  list of checkpoint files (one model per seed), or
      checkpoint   a single file (old single-fold setting)
      run_configs  run_config JSON per checkpoint (default run_config.json)
      mirror_tta   true -> each window is averaged with its mirror
      readme       (final_a2) every checkpoint's SHA-256 must appear in this file
      cache_key    (final_a2) every run's rebuilt DataConfig must hash to this key
    """

    def __init__(self, run_dir: str | None = None, checkpoint=None,
                 device: str | None = None, run_configs=None,
                 mirror_tta: bool | None = None, mode: str | None = None):
        mc = model_config(mode)
        self.mode = mc["mode"]
        self.run_dir = REPO / (run_dir or mc["run_dir"])
        ck = checkpoint or mc.get("checkpoints") or mc["checkpoint"]
        ck = [ck] if isinstance(ck, str) else list(ck)
        rcs = run_configs or (None if checkpoint else mc.get("run_configs")) or \
            ["run_config.json"] * len(ck)
        rcs = [rcs] if isinstance(rcs, str) else list(rcs)
        if len(rcs) != len(ck):
            raise ValueError("model.run_configs must list one file per checkpoint")
        self.ckpts = [self.run_dir / c for c in ck]
        self.ckpt = self.ckpts[0]                                # first model (tests)
        self.runs = [json.loads((self.run_dir / r).read_text(encoding="utf-8")) for r in rcs]
        self.run = self.runs[0]
        self.sha256 = [sha256_file(p) for p in self.ckpts]
        if mc.get("readme"):                                     # frozen models: hashes as published
            readme = (REPO / mc["readme"]).read_text(encoding="utf-8")
            bad = [p.name for p, h in zip(self.ckpts, self.sha256) if h not in readme]
            if bad:
                raise RuntimeError(f"checkpoint SHA-256 not in {mc['readme']}: {bad}")
        if mc.get("cache_key"):                                  # rebuilt data config of EVERY run
            for r in self.runs:
                key = data_config_from_run(r).key()
                if key != mc["cache_key"]:
                    raise RuntimeError(f"rebuilt DataConfig key {key} != {mc['cache_key']}")
        self.model_version = self.mode + ":" + ":".join(h[:8] for h in self.sha256)
        self.mirror_tta = bool(mc.get("mirror_tta", False) if mirror_tta is None else mirror_tta)
        a = self.run["args"]
        self.classes: list[str] = list(self.run["classes"])
        # every model of the ensemble must share classes, windows and preprocessing
        same = ("win", "stride", "config", "hands", "drop_prob")
        for r in self.runs[1:]:
            if list(r["classes"]) != self.classes or r["cache_key"] != self.run["cache_key"] \
                    or any(r["args"].get(k) != a.get(k) for k in same):
                raise RuntimeError("ensemble checkpoints differ in classes / data / window settings")
        self.dcfg = data_config_from_run(self.run)
        # the live/offline path implements exactly this baseline configuration
        if (self.dcfg.source, self.dcfg.selection, self.dcfg.use_quality_gate, a["hands"]) != \
                ("world", "pose0", False, False):
            raise RuntimeError("demo supports source=world, selection=pose0, no gate, no hands")
        self.win, self.stride = int(a["win"]), int(a["stride"])
        self.target_fps = float(self.dcfg.pre.target_fps)
        self.graph = body_graph(include_head=self.dcfg.pre.include_head,
                                include_hands=a["hands"])
        self.layout = self.graph.layout
        want = device or mc.get("device", "cuda:0")
        self.device = torch.device(want if torch.cuda.is_available() else "cpu")
        # same construction as scripts/train_research.py main()
        cfg = yaml.safe_load(open(REPO / a["config"], encoding="utf-8"))
        if a.get("drop_prob") is not None:
            cfg["model_args"]["drop_prob"] = a["drop_prob"]
        self.nets = []
        for path in self.ckpts:
            net = models.create(cfg["model_type"], **cfg["model_args"],
                                data_shape=[3, 4, self.win, self.graph.num_node, 1],
                                num_class=len(self.classes), A=torch.Tensor(self.graph.A),
                                parts=self.graph.parts).to(self.device)
            net.load_state_dict(torch.load(path, map_location=self.device))
            net.eval()
            self.nets.append(net)
        self.net = self.nets[0]                                  # first model (tests)
        self.last_model_ms = 0.0

    def describe(self) -> dict:
        """What the UI shows about the model."""
        return {"mode": self.mode, "model_version": self.model_version,
                "run_dir": str(self.run_dir.relative_to(REPO)).replace("\\", "/"),
                "checkpoints": [p.name for p in self.ckpts],
                "seeds": [r["args"].get("seed") for r in self.runs],
                "all_dev": bool(self.run["args"].get("all_dev", False)),
                "fold": None if self.run["args"].get("all_dev") else self.run["args"].get("fold"),
                "epochs": self.run["args"].get("epochs"),
                "mirror_tta": self.mirror_tta,
                "rule": ("option (d): mirror + %d-seed average" % len(self.nets))
                        if self.mirror_tta and len(self.nets) > 1 else
                        ("mirror TTA" if self.mirror_tta else
                         ("%d-model average" % len(self.nets) if len(self.nets) > 1 else "single model")),
                "device": str(self.device), "window_frames": self.win, "fps": self.target_fps,
                "params_per_model": int(sum(p.numel() for p in self.net.parameters()))}

    # ----------------------------------------------------------- clip building
    def clip_from_pose0(self, world: np.ndarray, present: np.ndarray, fps: float) -> dict:
        """Same steps as dataset_v2.build_clip for source=world, selection=pose0,
        no quality gate: missing frames NaN -> preprocess_clip with the clip fps."""
        x = world.astype(np.float32).copy()
        keep = present.astype(bool)
        x[~keep] = np.nan
        pre = PreprocessConfig(**{**asdict(self.dcfg.pre), "fps": float(fps)})
        out = preprocess_clip(x, keep, pre)
        return {k: out[k] for k in CLIP_KEYS}

    def dataset(self, clip: dict, max_windows=None) -> WindowDataset:
        """Evaluation windows (train=False: no mirror / augmentation), exactly as
        train_research builds val_ds."""
        return WindowDataset(clips={"clip": clip}, names=["clip"], labels={"clip": 0},
                             layout=self.layout, win=self.win, stride=self.stride,
                             max_windows=max_windows, train=False)

    @torch.no_grad()
    def logits(self, x: torch.Tensor, single: bool = False, return_features: bool = False):
        """x (N, 3, 4, T, V, 1) -> logits (N, C).
        single=True: first model, no mirror (bit-exact check against the eval code).
        Otherwise the configured rule: mean over models of (plain + mirror) / 2
        (the order of scripts/eval_tta.option_logits), or plain if mirror_tta is off.

        return_features=True -> (logits, features). features (N, C_feat, T_feat) = the
        EfficientGCN map just before global average pooling (the second output of
        EfficientGCN.forward, (N, C, T', V, M)), taken from the SAME plain forward
        passes that give the logits, averaged over the models (original orientation
        only, never the mirror), then over joints V and persons M. The logits are
        computed by exactly the same calls in the same order either way."""
        t0 = time.perf_counter()
        x = x.float()
        feats = []
        if single:
            out_t, f = self.net(x.to(self.device))
            out = out_t.cpu().numpy()
            feats.append(f)
        else:
            xm = mirror_batch(x.cpu(), self.layout) if self.mirror_tta else None
            per = []
            for net in self.nets:
                out_t, f = net(x.to(self.device))
                p = out_t.cpu().numpy()
                if return_features:
                    feats.append(f)
                if xm is not None:
                    p = (p + net(xm.to(self.device))[0].cpu().numpy()) / 2
                per.append(p)
            out = sum(per) / len(per)
        self.last_model_ms = 1000 * (time.perf_counter() - t0)
        if not return_features:
            return out
        fm = (sum(f.mean(dim=(3, 4)) for f in feats) / len(feats)).cpu().numpy()   # (N, C, T')
        return out, fm

    def window_logits(self, ds: WindowDataset, batch: int = 64,
                      single: bool = False) -> np.ndarray:
        xs = [ds[i][0] for i in range(len(ds))]
        if not xs:
            return np.zeros((0, len(self.classes)), np.float32)
        return np.concatenate([self.logits(torch.stack(xs[i:i + batch]), single=single)
                               for i in range(0, len(xs), batch)])

    def last_window(self, clip: dict) -> torch.Tensor | None:
        """The window ending at the last frame (window_starts always includes
        T - win), or None if it fails the min-present rule."""
        ds = self.dataset(clip)
        T = len(clip["mask"])
        for i, (_, s) in enumerate(ds.items):
            if s == max(T - self.win, 0):
                return ds[i][0]
        return None


def motion_speed(joints: np.ndarray, ok: np.ndarray, smooth: int, fps: float,
                 center: int) -> float:
    """'Not moving' rule (NOT the model). Mean speed of usable joints, in the
    normalised units of the model input (torso lengths) per second, after a
    moving average of `smooth` frames per joint (removes MediaPipe's frame-to-
    frame jitter). joints (T, V, 3); ok (T, V) = usable and visible.
    Only spans where the joint was usable for the whole average count; the
    centre joint (origin) is skipped. NaN if fewer than 20 joint-steps remain."""
    T = len(joints)
    k = max(int(smooth), 1)
    if T <= k:
        return float("nan")
    okf = ok.astype(np.float64)
    c = np.cumsum(np.concatenate([np.zeros((1,) + joints.shape[1:]), joints * okf[..., None]]), 0)
    n = np.cumsum(np.concatenate([np.zeros((1, joints.shape[1])), okf]), 0)
    cnt = n[k:] - n[:-k]
    ma = (c[k:] - c[:-k]) / np.maximum(cnt, 1)[..., None]
    full = cnt == k
    v = np.linalg.norm(np.diff(ma, axis=0), axis=-1) * fps
    m = full[1:] & full[:-1]
    m[:, center] = False
    return float(v[m].mean()) if m.sum() >= 20 else float("nan")


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def to_grid(ts: np.ndarray, present: np.ndarray, world: np.ndarray, t_end: float,
            n: int, fps: float, max_gap: float):
    """Put irregular timestamped frames on a regular grid of n points ending at
    t_end (step 1/fps). Linear interpolation between the two neighbouring
    frames when both have a pose and are <= max_gap apart; otherwise the
    nearest frame if it has a pose and is within one grid step; else missing.
    Returns x (n, 33, 3) with NaN for missing and valid (n,)."""
    grid = t_end - (n - 1 - np.arange(n)) / fps
    x = np.full((n, 33, 3), np.nan, np.float32)
    valid = np.zeros(n, bool)
    if len(ts) == 0:
        return x, valid
    hi = np.searchsorted(ts, grid, side="left")
    for k, g in enumerate(grid):
        h = hi[k]
        lo = h - 1
        cand = [i for i in (lo, h) if 0 <= i < len(ts)]
        if not cand:
            continue
        if lo >= 0 and h < len(ts) and present[lo] and present[h] and ts[h] - ts[lo] <= max_gap:
            dt = ts[h] - ts[lo]
            w = 0.0 if dt <= 0 else (g - ts[lo]) / dt
            x[k] = (1 - w) * world[lo] + w * world[h]
            valid[k] = True
            continue
        near = min(cand, key=lambda i: abs(ts[i] - g))
        if present[near] and abs(ts[near] - g) <= 1.0 / fps + 1e-6:
            x[k] = world[near]
            valid[k] = True
    return x, valid


class StreamRecognizer:
    """Per-connection live state: rolling buffer -> prediction every
    predict_every_s -> majority vote."""

    def __init__(self, rec: Recognizer):
        sc = demo_config()["stream"]
        self.rec = rec
        self.buffer_s = float(sc["buffer_seconds"])
        self.every = float(sc["predict_every_s"])
        # COACH_MAX_INTERP_GAP_S overrides stream.max_interp_gap_s for phone clients that send fewer
        # frames (a phone's still-photo capture gives ~3-6 fps; with 0.2 s, the limit until 2026-12-18, most grid points stayed missing).
        # Frames further apart are linearly interpolated; 0.5 s was checked on held-out clips thinned to 5-6 fps (demo.yaml).
        self.max_gap = float(os.environ.get("COACH_MAX_INTERP_GAP_S") or sc["max_interp_gap_s"])
        self.stable_need = int(sc["stable_votes"])
        nm = sc.get("not_moving") or {}
        self.still_thr = float(nm.get("threshold", 0.0))      # 0 disables the rule
        self.still_smooth = int(nm.get("smooth_frames", 15))
        self.still_vis = float(nm.get("min_visibility", 0.5))
        self.n_grid = int(round(self.buffer_s * rec.target_fps))
        if self.n_grid < rec.win:
            raise ValueError("buffer_seconds shorter than one window")
        self.votes: deque = deque(maxlen=int(sc["vote_size"]))
        self.reset()

    def reset(self):
        self.ts: list[float] = []
        self.present: list[bool] = []
        self.world: list[np.ndarray] = []
        self.vis: list[np.ndarray] = []
        self.first_t = None
        self.last_pred_t = None
        self.votes.clear()
        self.voted_run = (None, 0)          # (label, consecutive predictions)
        self.state = {"status": "warming", "label": None, "conf": 0.0, "top3": [],
                      "stable": False, "raw": None}

    def add(self, t: float, present: bool, world: np.ndarray | None,
            vis: np.ndarray | None = None):
        if self.first_t is None:
            self.first_t = t
        w = world if (present and world is not None) else np.full((33, 3), np.nan, np.float32)
        v = vis if (present and vis is not None) else np.zeros(33, np.float32)
        i = int(np.searchsorted(np.array(self.ts), t)) if self.ts else 0
        self.ts.insert(i, t)
        self.present.insert(i, bool(present))
        self.world.insert(i, w)
        self.vis.insert(i, v)
        cut = t - self.buffer_s - 1.0
        while self.ts and self.ts[0] < cut:
            self.ts.pop(0)
            self.present.pop(0)
            self.world.pop(0)
            self.vis.pop(0)

    def due(self, t: float) -> bool:
        return self.last_pred_t is None or t - self.last_pred_t >= self.every

    # A prediction is split in three so the heavy part can run in a worker thread
    # while new frames keep arriving: snapshot() and apply() touch the buffer and
    # the votes (event-loop thread only); compute() only reads its snapshot.
    def snapshot(self, t: float) -> dict | None:
        """Copy what compute() needs for the window ending at t. Returns None
        (and sets status 'warming') before one window of data has arrived."""
        self.last_pred_t = t
        rec = self.rec
        if self.first_t is None or t - self.first_t < rec.win / rec.target_fps:
            self.state.update(status="warming")
            return None
        return {"t": t, "ts": np.array(self.ts), "present": np.array(self.present),
                "world": np.stack(self.world), "vis": np.stack(self.vis)}

    def compute(self, snap: dict) -> dict:
        """Grid -> preprocess_clip -> last window -> model. Pure: reads only snap."""
        rec = self.rec
        x, valid = to_grid(snap["ts"], snap["present"], snap["world"], snap["t"],
                           self.n_grid, rec.target_fps, self.max_gap)
        if valid.sum() == 0:
            return {"status": "no_body"}
        clip = rec.clip_from_pose0(x, valid, rec.target_fps)
        xw = rec.last_window(clip)
        if xw is None:
            return {"status": "no_body"}
        speed = self.window_speed(snap, clip)
        if self.still_thr > 0 and np.isfinite(speed) and speed < self.still_thr:
            return {"status": "not_moving", "speed": speed}     # rule: model not run
        t0 = time.perf_counter()
        p = softmax(rec.logits(xw[None])[0])
        return {"status": "ok", "p": p, "speed": speed,
                "model_ms": 1000 * (time.perf_counter() - t0)}

    def window_speed(self, snap: dict, clip: dict) -> float:
        """Mean visible-joint speed over the last window (see motion_speed)."""
        rec = self.rec
        vis_g, _ = to_grid(snap["ts"], snap["present"],
                           np.repeat(snap["vis"][..., None], 3, -1), snap["t"],
                           self.n_grid, rec.target_fps, self.max_gap)
        vis = rec.layout.from_mediapipe(vis_g[..., :1])[..., 0]     # NaN = missing
        s = max(len(clip["mask"]) - rec.win, 0)
        ok = clip["joint_mask"][s:].astype(bool) & (np.nan_to_num(vis[s:]) >= self.still_vis)
        return motion_speed(clip["joints"][s:], ok, self.still_smooth, rec.target_fps,
                            rec.layout.center)

    def apply(self, res: dict, threshold: float) -> dict:
        """Fold one compute() result into the votes. Returns the updated state."""
        if res["status"] == "no_body":
            return self._no_body()
        if res["status"] == "not_moving":
            return self._no_body(status="not_moving", speed=res["speed"])
        p = res["p"]
        why = res.get("contradicted")             # src/inference/motion_check.py: this window votes for no exercise
        self.votes.append((NOBODY if why else int(p.argmax()), np.full(len(p), 1 / len(p)) if why else p))
        st = self._vote(threshold, p)
        st["why"] = why or ""
        sp = res.get("speed")
        st["speed"] = None if sp is None or not np.isfinite(sp) else float(sp)
        st["model_ms"] = round(float(res.get("model_ms", 0.0)), 1)
        return st

    def predict(self, t: float, threshold: float) -> dict:
        """Classify the window ending at t (all three steps, same thread)."""
        snap = self.snapshot(t)
        if snap is None:
            return self.state
        return self.apply(self.compute(snap), threshold)

    def _no_body(self, status: str = "no_body", speed: float | None = None) -> dict:
        """No usable window ('no_body') or the not-moving rule fired: forget the
        votes so nothing stays 'stable' (reps pause)."""
        self.votes.clear()
        self.voted_run = (None, 0)
        self.state = {"status": status, "label": None, "conf": 0.0, "not_sure": True,
                      "stable": False, "top3": [], "raw": None,
                      "speed": None if speed is None or not np.isfinite(speed) else float(speed)}
        return self.state

    def _vote(self, threshold: float, p_raw: np.ndarray) -> dict:
        labels = [v[0] for v in self.votes]
        counts = Counter(labels)
        best = max(counts.values())
        tied = {c for c, n in counts.items() if n == best}
        voted = next(l for l in reversed(labels) if l in tied)    # tie -> most recent
        mean_p = np.mean([v[1] for v in self.votes], axis=0)
        nobody = voted == NOBODY
        if nobody:
            voted = int(mean_p.argmax())                          # shown as the best guess of "not sure"
        conf = float(np.mean([v[1][voted] for v in self.votes]))
        sure = conf >= threshold and not nobody
        lab, run = self.voted_run
        self.voted_run = (voted, run + 1) if (lab == voted and sure) else (voted, 1 if sure else 0)
        order = np.argsort(-mean_p)[:3]
        self.state = {
            "status": "ok",
            "label": self.rec.classes[voted],
            "conf": conf,
            "not_sure": not sure,
            "stable": sure and self.voted_run[1] >= self.stable_need,
            "top3": [{"label": self.rec.classes[i], "p": float(mean_p[i])} for i in order],
            # all classes, same averaging as top3 (mean over the voted predictions)
            "probs": [{"label": c, "p": round(float(v), 4)} for c, v in zip(self.rec.classes, mean_p)],
            "raw": self.rec.classes[int(p_raw.argmax())],
            "raw_p": float(p_raw.max()),
        }
        return self.state
