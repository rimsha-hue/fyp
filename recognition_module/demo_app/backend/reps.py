"""Rep counting - a HEURISTIC, not the model.

Per class (demo_app/config/reps.yaml): a 1D joint-angle signal from the world
landmarks of the more visible body side, smoothed with an EMA, counted with a
hysteresis state machine: a rep is leaving the rest zone, crossing the active
threshold (the extreme reached there is the rep's peak), and coming back past
the rest threshold - provided the swing (peak-to-rest) is at least
min_prominence degrees and at least min_period_s passed since the last rep.

The session only feeds the counter while the recognised class is stable.
"""
from __future__ import annotations

import numpy as np

from demo_app.backend.settings import reps_config
from src.research.skeleton_layout import MP


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9 or not (np.isfinite(nu) and np.isfinite(nv)):
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))


def vec_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    return angle_deg(u, np.zeros_like(u), v)


class RepCounter:
    def __init__(self, cls: str, cfg: dict | None = None):
        rc = reps_config()
        c = {**rc["defaults"], **(cfg or rc["classes"][cls])}
        self.cls = cls
        self.signal = c["signal"]
        self.joints = c.get("joints")
        self.rest, self.active = float(c["rest"]), float(c["active"])
        self.down = self.rest > self.active          # movement makes the angle smaller
        self.alpha = float(c["ema_alpha"])
        self.min_prom = float(c["min_prominence"])
        self.min_period = float(c["min_period_s"])
        self.arc_joint = c.get("arc_joint")
        self.count = 0
        self.side_vis = {"left": 0.0, "right": 0.0}
        self.reset_state()

    def reset_state(self):
        """Forget the current half-done rep (keeps the count)."""
        self.ema = None
        self.phase = "wait_rest"                     # wait_rest -> ready -> active
        self.peak = None
        self.last_t = None
        self.last_rep_t = -1e9

    # ------------------------------------------------------------ signal
    def _side(self, vis: np.ndarray) -> str:
        names = self.joints or ["shoulder", "elbow"]
        for s in ("left", "right"):
            v = min(float(vis[MP[f"{s}_{j}"]]) for j in names)
            self.side_vis[s] = 0.8 * self.side_vis[s] + 0.2 * v
        return "left" if self.side_vis["left"] >= self.side_vis["right"] else "right"

    def measure(self, world: np.ndarray, vis: np.ndarray) -> dict | None:
        """Raw angle (degrees) + the MediaPipe indices used (for the UI arc)."""
        if world is None or vis is None:
            return None
        if self.signal == "angle":
            s = self._side(vis)
            idx = [MP[f"{s}_{j}"] for j in self.joints]
            a = angle_deg(*(world[i] for i in idx))
            return None if not np.isfinite(a) else {"value": a, "idx": idx, "side": s}
        if self.signal == "upper_arms":
            ls, rs = world[MP["left_shoulder"]], world[MP["right_shoulder"]]
            a = vec_angle_deg(world[MP["left_elbow"]] - ls, world[MP["right_elbow"]] - rs)
            return None if not np.isfinite(a) else {"value": a, "idx": None, "side": None}
        raise ValueError(self.signal)

    # ------------------------------------------------------------ counting
    def _in_rest(self, a):
        return a >= self.rest if self.down else a <= self.rest

    def _in_active(self, a):
        return a <= self.active if self.down else a >= self.active

    def step(self, t: float, angle: float) -> bool:
        """Feed one raw angle sample. Returns True when a rep was just counted."""
        if self.last_t is not None and t <= self.last_t:
            return False                             # out-of-order frame
        self.last_t = t
        self.ema = angle if self.ema is None else self.alpha * angle + (1 - self.alpha) * self.ema
        a = self.ema
        if self.phase == "wait_rest":
            if self._in_rest(a):
                self.phase, self.rest_extreme = "ready", a
            return False
        if self.phase == "ready":
            # most "rest-like" value since the rep started = baseline for prominence
            self.rest_extreme = max(self.rest_extreme, a) if self.down else min(self.rest_extreme, a)
            if self._in_active(a):
                self.phase, self.peak = "active", a
            return False
        # active: track the peak until back in the rest zone
        self.peak = min(self.peak, a) if self.down else max(self.peak, a)
        if self._in_rest(a):
            prom = abs(self.rest_extreme - self.peak)
            ok = prom >= self.min_prom and t - self.last_rep_t >= self.min_period
            if ok:
                self.count += 1
                self.last_rep_t = t
            self.phase, self.rest_extreme = "ready", a
            return ok
        return False
