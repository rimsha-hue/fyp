"""When did the person start moving, and when did the set open? For the "Detecting exercise..." display and for
measuring the delay only: nothing here feeds the recognition or a rep counter.

First movement = the first 0.5 s in which the visible body joints (MediaPipe world landmarks, hip centred) moved faster
than the demo's not-moving threshold, twice in a row: distance between the joints' mean positions in two neighbouring
0.5 s spans, in torso lengths per second. The reported time is the start of that 0.5 s (good to about half a second).
Only live frames count, not the 3-2-1 countdown.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from src.research.skeleton_layout import MP

SPAN_S = 0.5
JOINTS = [MP[f"{s}_{j}"] for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left", "right")]
SHOULDERS, HIPS = JOINTS[:2], JOINTS[6:8]


class Detection:
    def __init__(self, speed_threshold: float, min_vis: float = 0.5):
        self.thr, self.min_vis = speed_threshold, min_vis
        self.reset()

    def reset(self) -> None:
        self.buf: deque = deque()               # (t, joints), NaN where not visible
        self.first_t = None
        self.hits = 0
        self.move_t = self.open_t = self.label = None

    def add(self, t: float, present: bool, world, vis) -> None:
        if self.move_t is not None or (self.buf and t <= self.buf[-1][0]):
            return
        if not present or world is None or vis is None:
            return
        if self.first_t is None:
            self.first_t = t
        x = np.asarray(world, float)[JOINTS].copy()
        torso = np.linalg.norm(np.asarray(world, float)[SHOULDERS].mean(0) - np.asarray(world, float)[HIPS].mean(0))
        x[np.asarray(vis)[JOINTS] < self.min_vis] = np.nan
        self.buf.append((t, x / torso if torso > 1e-6 else np.full_like(x, np.nan)))
        while self.buf[0][0] <= t - 2 * SPAN_S:
            self.buf.popleft()
        if t - self.first_t < 2 * SPAN_S:
            return
        old = [x for s, x in self.buf if s <= t - SPAN_S]
        new = [x for s, x in self.buf if s > t - SPAN_S]
        if min(len(old), len(new)) < 2:
            return
        d = np.linalg.norm(np.mean(new, 0) - np.mean(old, 0), axis=1)       # NaN unless visible throughout
        d = d[np.isfinite(d)]
        self.hits = self.hits + 1 if len(d) >= 4 and d.mean() / SPAN_S >= self.thr else 0
        if self.hits == 1:
            # already moving in the very first second: it started with the set
            self.start = self.first_t if t - self.first_t < 2 * SPAN_S + 0.2 else t - SPAN_S
        if self.hits == 2:
            self.move_t = self.start

    def open(self, t: float, label) -> bool:
        """The set opened at t. True the first time."""
        if self.open_t is not None:
            return False
        self.open_t, self.label = t, label
        return True

    def report(self) -> dict:
        d = None if self.move_t is None or self.open_t is None else round(self.open_t - self.move_t, 2)
        return {"first_movement_t": self.move_t, "set_open_t": self.open_t, "movement_to_open_s": d}
