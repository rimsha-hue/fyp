"""Rep counter that follows the exercise's own joint through a full there-and-back movement (Stage 18).

A rep = rest -> working position -> back towards rest, on the joint angle that defines the exercise (elbow for a curl, knee
for a squat ...). Turning points must be at least `thr` degrees apart, thr = max(min_rom, frac x usual size of this set's
reps). Standing still gives a few degrees of jitter, so it counts nothing. The number of reps, their speed and the model's
features play no role.

A completed movement is then checked. The body must be back where it was (walking up to the camera is not a rep), and it must
be this exercise:
  the model sees this exercise during the rep           -> counts
  the model is sure of another exercise                 -> does not count (squat / deadlift, which it mixes up: shape decides)
  the model is not sure, or there is no prediction      -> the shape of the movement decides (cycles.yaml, src/live/rep_shape.py)

    c = CycleCounter("squat")
    c.add(row)            # every frame, src/form_rules/measures.measure(...)
    c.add_prediction(t, {"squat": 0.8, ...})    # every 0.5 s, optional; {} = the model's label was contradicted
    c.reps                # [Rep] so far; the last rep's end may still move until the next one starts
    c.finish()            # end of the set
Settings: cycles.yaml. Tuning and results: results/stage_18_live_fixes/README.md.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from src.form_rules.measures import COL, NAMES, median
from src.live.rep_shape import shape

CONFIG = Path(__file__).with_name("cycles.yaml")
SMOOTH_S = 0.2            # moving average after a 5-sample median
GRID = 1 / 30             # samples are put on this grid, so the frame rate does not matter
REST = 0.2                # share of thr that still counts as the rest position
MAX_GAP_S = 1.0           # joint not seen for longer: the movement under way is forgotten

NOT_THIS, PLACE = "not this exercise", "moved to another place"
MODEL_YES, MODEL_NO = 0.4, 0.7                  # mean probability during the rep; 0.7 = the model's own "sure" limit
LOOK_ALIKE = {"squat", "deadlift"}
AROUND = 3                # reps before and after that are looked at for the exercise check


@lru_cache(maxsize=1)
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@dataclass
class Rep:
    start: float
    peak: float
    end: float
    rise: float                           # degrees from rest to the working position
    fall: float                           # degrees back
    top: float = 0.0                      # signal at the working position
    t_low: float = 0.0                    # last time the return went further
    mark: float = 0.0                     # how far the return was at t_low
    rest: float | None = None             # rest position of this person so far in the set (signal)
    cut: bool = False                     # the recording starts or ends inside this rep
    side: str = ""
    ok: bool = True
    why: str = ""                         # reason when ok is False


class Cycle:
    """Turning points of one signal, one sample at a time. Working position = high values."""

    def __init__(self, min_rom: float, frac: float, back: float):
        self.min_rom, self.frac, self.back = min_rom, frac, back
        self.reps: list = []
        self.sizes: list = []
        self._restart()

    def _restart(self):
        self.state = "start"              # start (rest not seen yet) | up (moving to / at the working position) | down
        self.first = None                 # (highest value, its time) before the first rest position
        self.lo = self.hi = None
        self.t_lo = self.t_hi = None
        self.last = None

    def thr(self) -> float:
        return max(self.min_rom, self.frac * float(np.median(self.sizes[-5:]))) if self.sizes else self.min_rom

    def gap(self):
        self._restart()

    def add(self, t: float, v: float) -> bool:
        """-> True when a rep was completed by this sample."""
        self.last = (t, v)
        if self.state == "start":
            if not self.reps and (self.first is None or v > self.first[0]):
                self.first = (v, t)
            self._rest(t, v)
            return False
        if self.state == "up":
            if v > self.hi:
                self.hi, self.t_hi = v, t
            rise = self.hi - self.lo
            if self.hi - v >= max(self.thr(), self.back * rise):
                self.reps.append(Rep(self.t_lo, self.t_hi, t, rise, self.hi - v, top=self.hi, t_low=t, mark=self.hi - v))
                self.sizes.append(rise)
                self.state, self.lo, self.t_lo, self.end_v = "down", v, t, v
                return True
            return False
        # down: the return goes on until the next rise; the rep's end follows it
        r = self.reps[-1]
        if v < self.end_v - REST * self.thr():            # a slow drift while resting does not make the rep longer
            self.end_v, r.end = v, t
        if r.top - v > r.fall:
            if r.top - v >= r.mark + 1.5:                  # still clearly on its way; a drift of a degree is not
                r.t_low, r.mark = t, r.top - v
            r.fall = r.top - v
        self._rest(t, v)
        return False

    def _rest(self, t: float, v: float) -> None:
        """Follow the rest position; the next rep starts when the signal last was near it."""
        if self.lo is None or v < self.lo:
            self.lo = v
        if v <= self.lo + REST * self.thr():
            self.t_lo = t
        if v - self.lo >= self.thr():
            if self.state == "start" and not self.reps:
                self.first_lo = self.lo
            self.state = "up"
            self.hi, self.t_hi = v, t

    def finish(self, edge: float, edge_back: float, trimmed: bool) -> bool:
        """A last rep cut off by the end of the set counts when it was as big as usual and the return had begun.
        trimmed: the recording starts inside the set, so a first rep that starts at the working position counts too. Never live:
        there the person is only getting ready."""
        if trimmed and self.first and self.reps and self.first[1] < self.reps[0].start:
            r, size = self.reps[0], self.first[0] - self.first_lo
            if size >= edge * float(np.median(self.sizes)):
                self.reps.insert(0, Rep(self.first[1], self.first[1], r.start, size, size, cut=True))
        if self.state != "up" or not self.sizes or self.last is None:
            return False
        usual, rise, (t, v) = float(np.median(self.sizes)), self.hi - self.lo, self.last
        if rise >= edge * usual and self.hi - v >= edge_back * rise:
            self.reps.append(Rep(self.t_lo, self.t_hi, t, rise, self.hi - v, cut=True))
            self.state = "start"
            return True
        return False


class _Track:
    """One arm or leg: raw samples -> 30 fps grid -> median + mean -> Cycle."""

    def __init__(self, name: str, cols: tuple, sign: float, c: dict):
        self.name, self.cols, self.sign = name, [COL[x] for x in cols], sign
        self.cycle = Cycle(c["min_rom"], c["frac"], c["back"])
        self.seen = self.total = 0
        self.k = max(1, int(round(SMOOTH_S / GRID)))
        self.grid: deque = deque(maxlen=5)               # running median of 5, then a mean of k
        self.med: deque = deque(maxlen=self.k)
        self.raw_t = self.raw_v = None
        self.lo = self.hi = None
        self.seen_v: list = []                           # the signal so far, for the person's own rest position
        self.rested = 0

    def add(self, row) -> None:
        self.total += 1
        v = [row[c] for c in self.cols if math.isfinite(row[c])]
        if not v:
            return
        self.seen += 1
        t, v = float(row[0]), self.sign * float(np.mean(v))
        if self.raw_t is not None and t <= self.raw_t:
            return                                       # frames can arrive out of order
        t0, v0 = self.raw_t, self.raw_v
        if t0 is None or t - t0 > MAX_GAP_S:
            if t0 is not None:
                self.cycle.gap()
            self.grid.clear()
            self.med.clear()
            self.next, t0, v0 = t, t, v
        while self.next <= t + 1e-9:
            w = 0.0 if t <= t0 else (self.next - t0) / (t - t0)
            self._grid(self.next, v0 + w * (v - v0))
            self.next += GRID
        self.raw_t, self.raw_v = t, v

    def _grid(self, t: float, v: float) -> None:
        self.grid.append(v)
        g = sorted(self.grid)
        n = len(g)
        self.med.append(g[n // 2] if n % 2 else (g[n // 2 - 1] + g[n // 2]) / 2)
        y = sum(self.med) / len(self.med)
        self.lo = y if self.lo is None else min(self.lo, y)
        self.hi = y if self.hi is None else max(self.hi, y)
        self.seen_v.append(y)
        reps = self.cycle.reps
        n, low = len(reps), reps[-1].t_low if reps else None
        self.cycle.add(t - (2 + (self.k - 1) / 2) * GRID, y)     # both filters look back: give the sample its true time

        reps = self.cycle.reps
        if reps and (len(reps) != n or reps[-1].t_low != low or reps[-1].rest is None):
            # 5 % point, not the extreme: one bad frame must not set the standard for the whole set
            reps[-1].rest = float(np.percentile(self.seen_v, 5))

    def share(self) -> float:
        return self.seen / max(self.total, 1)

    def score(self) -> float:
        """Arm / leg to trust: seen most of the time first, then the bigger movement."""
        return min(self.share(), 0.8) * 100 + (0 if self.lo is None else min(self.hi - self.lo, 90) / 9)


class CycleCounter:
    def __init__(self, exercise: str, cfg: dict | None = None, gate: bool = True, trimmed: bool = False):
        c = cfg or config()
        self.exercise = exercise
        self.c = {**c["defaults"], **c["exercises"][exercise]}
        s = (-1.0 if self.c["working"] == "small" else 1.0) * float(self.c.get("scale", 1))
        j = self.c["signal"]
        if j in COL:
            self.tracks = [_Track("both", (j,), s, self.c)]
        else:
            self.tracks = [_Track("left", (f"{j}_l",), s, self.c), _Track("right", (f"{j}_r",), s, self.c),
                           _Track("both", (f"{j}_l", f"{j}_r"), s, self.c)]
        self.rows: list = []
        self.gate, self.trimmed = gate, trimmed
        self.preds: list = []                            # (t, {exercise: probability})
        self._judged: dict = {}
        self._stamp, self._all = None, []
        self.done = False

    def add(self, row) -> None:
        self.rows.append(row)
        for tr in self.tracks:
            tr.add(row)

    def add_prediction(self, t: float, probs: dict) -> None:
        self.preds.append((float(t), probs))

    def model_says(self, r: Rep) -> str:
        """"yes" | "no" | "" (not sure / no prediction). A prediction at t describes the 2 s before t."""
        P = [p for t, p in self.preds if r.start + 0.5 <= t <= r.end + 1.0]
        if not P:
            return ""
        mean = {k: sum(p.get(k, 0.0) for p in P) / len(P) for k in {k for p in P for k in p}}
        if mean.get(self.exercise, 0.0) >= MODEL_YES:
            return "yes"
        other = max(((v, k) for k, v in mean.items() if k != self.exercise), default=(0.0, ""))
        return "no" if other[0] >= MODEL_NO and {other[1], self.exercise} != LOOK_ALIKE else ""

    def finish(self) -> None:
        if not self.done:
            self.done = True
            for tr in self.tracks:
                tr.cycle.finish(self.c["edge"], self.c["edge_back"], self.trimmed)

    def track(self) -> _Track:
        return max(self.tracks, key=lambda tr: tr.score() + (self.c["both_bonus"] if tr.name == "both" else 0))

    @property
    def all_reps(self) -> list:
        """Every completed movement with its verdict. The exercise check looks at the set: one odd rep among good ones counts,
        a set that is mostly something else does not. So a verdict can still change while the set grows."""
        tr = self.track()
        reps = tr.cycle.reps
        stamp = (tr.name, len(reps), reps[-1].end if reps else None, len(self.preds), self.done)
        if stamp == self._stamp:
            return self._all
        out = list(reps)
        own = []
        for r in out:
            key = (tr.name, r.start, r.peak)
            v = self._judged.get(key)
            if v is None or v[0] != r.end:
                v = self._judged[key] = (r.end, judge(self.window(r.start, r.end), self.c) if self.gate else "")
            own.append(v[1])
        for i, r in enumerate(out):
            r.side, r.why = tr.name, own[i]
            if self.gate and not own[i].startswith(PLACE):
                says = self.model_says(r)
                near = own[max(0, i - AROUND):i + AROUND + 1]
                if says == "no":
                    r.why = f"{NOT_THIS} (the model sees another one)"
                elif says == "yes" or 2 * sum(not w.startswith(NOT_THIS) for w in near) > len(near):
                    r.why = ""
            r.ok = not r.why
        self._stamp, self._all = stamp, out
        return out

    @property
    def reps(self) -> list:
        return [r for r in self.all_reps if r.ok]

    @property
    def count(self) -> int:
        return len(self.reps)

    def past_peak(self) -> Rep | None:
        """The movement under way, once it has turned back from its working position: what is judged there is known now."""
        y = self.track().cycle
        if y.state != "up" or y.last is None or y.hi - y.last[1] < max(10.0, 0.12 * (y.hi - y.lo)):
            return None
        return Rep(y.t_lo, y.t_hi, y.last[0], y.hi - y.lo, y.hi - y.last[1])

    def rising(self) -> bool:
        return self.track().cycle.state == "up"

    def returned(self, r: Rep) -> tuple | None:
        """(where the return of this rep ended, this person's own rest position), in the units of the joint angle."""
        if r.rest is None:
            return None
        k = self.track().sign
        return float(round((r.top - r.fall) / k)), float(round(r.rest / k))

    @property
    def arm(self) -> str | None:
        n = self.track().name
        return n if n in ("left", "right") else None

    def window(self, t0: float, t1: float) -> np.ndarray:
        n = len(self.rows)
        i = n
        while i > 0 and self.rows[i - 1][0] >= t0 - 1e-6:
            i -= 1
        a = np.array(self.rows[i:], float).reshape(-1, len(NAMES))
        return a[a[:, 0] <= t1 + 1e-6]


# ---------------------------------------------------------------- is this movement a rep of this exercise?
def _ends(a: np.ndarray, name: str) -> tuple:
    """Median at the start and at the end of the movement (first / last 0.25 s, at least 2 rows)."""
    k = max(2, int((a[:, 0] <= a[0, 0] + 0.25).sum()))
    return median(a[:k, COL[name]]), median(a[-k:, COL[name]])


def moved_away(a: np.ndarray) -> tuple:
    """(size ratio, shift in trunk lengths) of the body between the start and the end of the movement."""
    sizes = []
    for n in ("torso", "width"):
        x, y = _ends(a, n)
        ref = median(a[:, COL["torso"]])
        if math.isfinite(x) and math.isfinite(y) and min(x, y) > 0.25 * ref:
            sizes.append(max(x, y) / min(x, y))
    size = min(sizes) if sizes else float("nan")          # both must change: one alone is a turn or a bend
    ref = np.nanmax([median(a[:, COL["torso"]]), median(a[:, COL["width"]]), 1e-6])
    (x0, x1), (y0, y1) = _ends(a, "mid_x"), _ends(a, "mid_y")
    return size, math.hypot(x1 - x0, y1 - y0) / ref


def judge(a: np.ndarray, c: dict) -> str:
    """'' = a rep; otherwise the reason it is not."""
    if len(a) < 3:
        return "not seen"
    size, shift = moved_away(a)
    if size > c["max_size"] or shift > c["max_shift"] or (size > c["size_and_shift"][0] and shift > c["size_and_shift"][1]):
        return PLACE
    f = shape(a)
    for name, (lo, hi) in (c.get("shape") or {}).items():
        if f[name] < lo or f[name] > hi:                  # NaN = not visible: no evidence against it
            return f"{NOT_THIS} ({name} {f[name]:.2f})"
    return ""
