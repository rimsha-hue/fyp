"""Form checks of one rep, for all 10 exercises. Which checks exist, their limits, views and cues: rules.yaml.

A check turns the rows of one rep (curl.frame_row) into one number and compares it with its limit:
  pass | fail | not_assessable (joints not visible, wrong camera view, no real movement)
role "range": the rep did not reach the full range -> it is a partial rep.   role "form": a form fault.
status "logged": computed and kept in the report, but it never gives a cue and never makes a rep invalid, because it flagged
too many ordinary reps or could be tested on too few people (results/stage_18_live_fixes/README.md).
"""
from __future__ import annotations

import math

import numpy as np

from src.form_rules.measures import NAN, finite, median, smooth, view_name

MIN_SAMPLES = 5           # samples of the main joint a rep needs
MIN_SHARE = 0.6           # share of the rep in which a check's joints must be visible
MAIN = {                  # joint shown as range of motion; which end is the working position
    "barbell_biceps_curl": ("elbow", "min"), "tricep_pushdown": ("elbow", "max"), "push_up": ("elbow", "min"),
    "tricep_dips": ("elbow", "min"), "pull_up": ("elbow", "min"), "lateral_raise": ("upper", "max"),
    "chest_fly_machine": ("c_arms", "min"), "squat": ("knee", "min"), "deadlift": ("hip", "min"), "leg_raises": ("hip", "min"),
}
FLIP = 45.0               # trunk lean this far from the rep's median while standing = a skeleton placed wrongly, not a swing
LEGS = {"squat", "deadlift", "leg_raises"}       # nearer leg instead of nearer arm


class Rep:
    """Columns of one rep by name. `cols` maps a name to its column index; a missing column reads as NaN."""

    def __init__(self, exercise: str, a: np.ndarray, side: str, cols: dict):
        self.a, self.s, self.cols, self.n = a, side[0], cols, len(a)
        # median over about 0.17 s. Always 5 rows, as before, lasts 0.7 s at a webcam's 7 fps and flattens the movement
        dt = float(np.median(np.diff(a[:, 0]))) if len(a) > 1 else 0.0
        self.k = 5 if dt <= 0.05 else 3 if dt <= 0.1 else 1
        name, end = MAIN[exercise]
        self.main = self.smooth(name if name in cols else f"{name}_{self.s}")
        v = -self.main if end == "min" else self.main
        self.ranged = int(np.isfinite(self.main).sum()) >= max(MIN_SAMPLES, MIN_SHARE * self.n)
        if not self.ranged and exercise == "squat":        # knee hidden (side view, trunk leaning over it): the hip gives the bottom
            v = -self.smooth(f"c_hip_{self.s}")
        self.work = int(np.nanargmax(v)) if np.isfinite(v).any() else 0       # index of the working position
        v = finite(self.col("view"))
        self.view = view_name(float(np.median(v))) if len(v) else _span_view(median(self.col("span")))

    def col(self, name: str) -> np.ndarray:
        return self.a[:, self.cols[name]] if name in self.cols and self.a.shape[1] > self.cols[name] else np.full(self.n, np.nan)

    def smooth(self, name: str) -> np.ndarray:
        return smooth(self.col(name), self.k)

    def near(self, name: str) -> np.ndarray:
        return self.smooth(f"{name}_{self.s}")

    def seen(self, v: np.ndarray) -> bool:
        return self.n > 0 and np.isfinite(v).sum() >= max(3, MIN_SHARE * self.n)

    def pc(self, v: np.ndarray, p: float) -> float:
        """Percentile over the whole rep; NaN when not visible enough. Not the extreme: one bad frame must not fail a rep."""
        return float(np.nanpercentile(v, p)) if self.seen(v) else NAN

    def at_work(self, v: np.ndarray) -> float:
        return median(v[max(0, self.work - 1):self.work + 2])

    def size(self) -> float:
        return float(np.nanmax([median(self.col("torso")), median(self.col("width")), 1e-6]))


def _span_view(span: float) -> str:
    """Old estimate from the shoulder width in the picture; only for rows without the shoulder-line angle."""
    if not math.isfinite(span):
        return "not_assessable"
    return "front" if span >= 0.15 else "side" if span <= 0.04 else "diagonal"


def _swing(v) -> float:
    """Front view: a lean shortens the trunk in the picture -> lean range in degrees."""
    v = finite(v)
    v = v[v > 0]
    return float(np.degrees(np.arccos(np.clip(np.percentile(v, 5) / np.percentile(v, 95), 0, 1)))) if len(v) >= 3 else NAN


def _early_hips(r: Rep) -> float:
    """Deadlift: share of their way up the hips have done minus the shoulders' share, after the first third of the shoulders'
    rise. 0 = together, large = the hips shoot up first."""
    sh, hip = r.smooth("sh_y"), r.smooth("hip_y")
    if not (r.seen(sh) and r.seen(hip)):
        return NAN
    i = int(np.nanargmax(sh))                              # lowest point (picture y grows downwards)
    up_s, up_h = sh[i] - sh[i:], hip[i] - hip[i:]
    top_s, top_h = np.nanmax(up_s), np.nanmax(up_h)
    if len(up_s) < 4 or top_s < 0.3 * r.size() or top_h < 0.1 * r.size():
        return NAN
    k = int(np.argmax(np.nan_to_num(up_s / top_s) >= 1 / 3))
    return float(up_h[k] / top_h - up_s[k] / top_s)


def _diff(r: Rep, name: str) -> float:
    return abs(r.at_work(r.smooth(f"{name}_l")) - r.at_work(r.smooth(f"{name}_r")))


def _both(r: Rep, name: str) -> np.ndarray:
    P = np.stack([r.smooth(f"{name}_l"), r.smooth(f"{name}_r")])
    ok = np.isfinite(P).any(0)
    out = np.full(r.n, np.nan)
    out[ok] = np.nanmax(P[:, ok], axis=0)
    return out


def _sway(r: Rep) -> float:
    lean = r.smooth("lean")
    if r.seen(lean):
        lean[np.abs(lean - np.nanmedian(lean)) > FLIP] = np.nan
    return r.pc(lean, 95) - r.pc(lean, 5)                  # not max - min: one bad frame would decide it


def _curl_sway(r: Rep) -> float:
    front = _swing(r.smooth("tr")) if r.view == "front" else NAN
    return front if math.isfinite(front) else _sway(r)


def _stance(r: Rep) -> float:
    v = r.col("stance")
    return median(v) if r.seen(v) else NAN


# measure name in rules.yaml -> number
MEASURES = {
    "elbow_smallest": lambda r: r.pc(r.near("elbow"), 0),
    "elbow_largest": lambda r: r.pc(r.near("elbow"), 100),
    "knee_smallest": lambda r: r.pc(r.near("knee"), 0),
    "knee_p10": lambda r: r.pc(r.near("knee"), 10),
    "hip_largest": lambda r: r.pc(r.near("hip"), 95),
    "hip_range": lambda r: r.pc(r.near("leg"), 95) - r.pc(r.near("leg"), 5),
    "leg_smallest": lambda r: r.pc(r.near("leg"), 5),
    "upper_arm_p90": lambda r: r.pc(r.near("upper"), 90),
    "upper_arm_at_bottom": lambda r: r.at_work(r.smooth(f"flare_{r.s}")),
    "hand_height_at_top": lambda r: r.at_work(r.smooth("hand_h")),
    "arm_height": lambda r: r.at_work(_both(r, "upper")),
    "arm_difference": lambda r: _diff(r, "upper"),
    "hands_uneven": lambda r: r.at_work(r.smooth("hand_dy")),
    "lean_at_bottom": lambda r: r.at_work(r.smooth("lean")),
    "lean_p90": lambda r: r.pc(r.smooth("lean"), 90),
    "sway": _sway,
    "curl_sway": _curl_sway,
    "body_line_p10": lambda r: r.pc(r.near("leg"), 10),
    "knee_ankle_ratio": lambda r: r.at_work(r.smooth("ratio")),
    "knee_past_toe": lambda r: r.at_work(r.smooth(f"past_{r.s}")),
    "stance": _stance,
    "bar_distance": lambda r: r.pc(r.near("bar"), 90),
    "hips_before_shoulders": _early_hips,
    "hand_gap_smallest": lambda r: r.pc(r.smooth("hand_gap"), 5),
    "chin_below_hands": lambda r: r.at_work(r.smooth("nose_y") - r.smooth("hand_y")) / r.size(),
}


# measures that are final as soon as the movement turns back from its working position
AT_PEAK = {"hand_height_at_top", "knee_smallest", "leg_smallest", "lean_at_bottom", "knee_past_toe", "knee_ankle_ratio", "upper_arm_at_bottom", "arm_height",
           "arm_difference", "hands_uneven", "hand_gap_smallest", "chin_below_hands"}


def known_at(exercise: str, c: dict) -> str:
    """"peak" | "return" (only when the joint is back at rest) | "rep" (over the whole rep)."""
    if "own" in c or c["measure"] == "hip_largest":
        return "return"
    if c["measure"] in AT_PEAK or c["measure"] == f"elbow_{'largest' if MAIN[exercise][1] == 'max' else 'smallest'}":
        return "peak"
    return "rep"


def limit_of(c: dict, view: str):
    """The limit that applies in this view: a number, or (low, high)."""
    if "low" in c:
        return c["low"], c["high"]
    return c.get(f"limit_{view}", c["limit"])


def shown(limit) -> float | str:
    return f"{limit[0]}-{limit[1]}" if isinstance(limit, tuple) else limit


def grade(exercise: str, a: np.ndarray, side: str, cols: dict, rules: dict, returned: tuple | None = None,
          usual: dict | None = None) -> dict:
    """rules = the exercise's block of rules.yaml. -> view, range of motion, every check, rep type.
    returned = (angle where the return ended, own rest angle) from CycleCounter.returned. Without it a check with `own` falls back
    to the largest angle inside the rep, which also sees the straight arm the rep started from.
    usual = {check: the person's usual value in earlier good reps of this set and view}, for checks with `rise`: people differ in
    how far they lean, so a rep also fails when it is `rise` more than usual and above `floor`."""
    checks = {k: {"status": "not_assessable", "value": None, "threshold": shown(limit_of(c, "")),
                  "logged": c.get("status") == "logged", "trial": c.get("status") == "trial"} for k, c in rules.items()}
    out = {"view": "not_assessable", "side": side, "top": None, "bottom": None, "rom": None, "checks": checks, "failed": [],
           "type": "unverified"}
    if not len(a):
        return out
    r = Rep(exercise, a, side, cols)
    if exercise in LEGS and not r.ranged:                  # the person turned during the set: the other leg may be the one in view
        o = Rep(exercise, a, "right" if side == "left" else "left", cols)
        if np.isfinite(o.main).sum() > np.isfinite(r.main).sum():
            r, out["side"] = o, "right" if side == "left" else "left"
    out["view"] = r.view
    if r.view == "not_assessable" or not (r.ranged or exercise == "squat"):
        return out
    if r.ranged:
        lo, hi = float(np.nanmin(r.main)), float(np.nanmax(r.main))
        out.update(top=round(lo, 1), bottom=round(hi, 1), rom=round(hi - lo, 1))
        if hi - lo < MIN_MOVEMENT:
            return out
    ranges = []
    for k, c in rules.items():
        if r.view not in c["views"] or (c["role"] == "range" and not r.ranged):
            continue
        lim = limit_of(c, r.view)
        if "own" in c and returned is not None:
            v, own = returned
            lim = round(max(lim, own - c["own"]), 1)
            checks[k]["own"] = round(own, 1)
        else:
            v = MEASURES[c["measure"]](r)
        if not math.isfinite(v):
            continue
        u = (usual or {}).get((k, r.view))
        if "rise" in c and u is not None:
            lim = round(min(lim, max(c["floor"], u + c["rise"])), 1)
        bad = not lim[0] <= v <= lim[1] if isinstance(lim, tuple) else v > lim if c["fails"] == "above" else v < lim
        checks[k].update(status="fail" if bad else "pass", value=round(v, 2 if abs(v) < 10 else 1), threshold=shown(lim))
        if not checks[k]["logged"]:
            if bad:
                out["failed"].append(k)
            if c["role"] == "range":
                m = c.get("margin", 0)
                ranges.append(v <= lim + m if c["fails"] == "above" else v >= lim - m)
    need = [k for k, c in rules.items() if c["role"] == "range" and c.get("status") != "logged"]
    if need and not ranges:
        out["type"] = "form_failed" if out["failed"] else "unverified"       # range not judged: never "valid", but a seen fault counts
    elif not all(ranges):
        out["type"] = "partial"
    else:
        out["type"] = "form_failed" if out["failed"] else "valid_full"
    return out


MIN_MOVEMENT = 15.0       # degrees of the main joint; less is not a rep


def cue_of(result: dict, rules: dict) -> dict | None:
    """The one cue to give for a rep: the first failed check in the order of rules.yaml (its priority)."""
    for k, c in rules.items():
        if k in result["failed"]:
            return {"id": k, "text": c["cue"], "joints": c.get("joints", []), "kind": "fix", "trial": c.get("status") == "trial"}
    return None
