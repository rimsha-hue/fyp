"""One frame -> a row of derived numbers. The only place where landmarks are turned into measurements: the rep counter
(src/live/cycle_counter.py), the recognition check (src/inference/motion_check.py) and the form rules all read these rows.
No landmark is kept.

Angles come from the MediaPipe WORLD landmarks (degrees). Heights and distances in the picture come from the image
landmarks, corrected for the aspect ratio. A value is NaN when a landmark it needs has visibility < 0.5.

View = angle between the shoulder line and the picture plane (0 = facing the camera, 90 = side on). It does not depend on how
far away the person stands; the shoulder width in the picture does.
"""
from __future__ import annotations

import math

import numpy as np

from src.research.skeleton_layout import MP

MIN_VIS = 0.5
COUNT_VIS = 0.1                           # MediaPipe still places hidden joints well enough to see a movement, not to judge form
NAN = float("nan")
VIEW_FRONT, VIEW_SIDE = 25.0, 60.0        # degrees of the shoulder line
DEFAULT_ASPECT = 16 / 9

NAMES = (
    "t",
    "elbow_l", "elbow_r",                 # shoulder-elbow-wrist
    "upper_l", "upper_r",                 # hip-shoulder-elbow: upper arm against the trunk
    "hip_l", "hip_r",                     # shoulder-hip-knee
    "knee_l", "knee_r",                   # hip-knee-ankle
    "leg_l", "leg_r",                     # shoulder-hip-ankle: body line
    "arms",                               # angle between the two upper arms
    "lean",                               # trunk from vertical, 0 = upright, 90 = lying
    "view",                               # shoulder line from the picture plane
    "hand_h",                             # hands above (+) or below (-) the shoulders, trunk lengths, world
    "hand_gap",                           # wrist to wrist / shoulder width, world
    "bar_l", "bar_r",                     # wrist to mid-foot, horizontal, trunk lengths, world
    "sh_y", "hip_y", "hand_y", "nose_y",  # picture heights (down = larger), picture heights of 1
    "mid_x", "mid_y",                     # body centre in the picture
    "torso", "width",                     # picture trunk length and shoulder width
    "z_arm_l", "z_arm_r", "z_leg_l", "z_leg_r",
    "c_arms", "c_hip_l", "c_hip_r", "c_elbow_l", "c_elbow_r",   # for COUNTING only: joints hidden by a machine or the body allowed
    "hand_dy",                            # one hand higher than the other, each against its own shoulder, picture trunk lengths
)
COL = {n: i for i, n in enumerate(NAMES)}


def _angle(u, v) -> float:
    nu, nv = math.sqrt(float(u @ u)), math.sqrt(float(v @ v))
    if nu < 1e-6 or nv < 1e-6:
        return NAN
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv)))))


def empty_row(t: float) -> tuple:
    return (float(t),) + (NAN,) * (len(NAMES) - 1)


def measure(t: float, present: bool, world, vis, img=None, aspect: float | None = None) -> tuple:
    """-> one value per NAMES entry."""
    if not present or world is None or vis is None:
        return empty_row(t)
    W, V = np.asarray(world, float), np.asarray(vis, float)
    r = dict.fromkeys(NAMES, NAN)
    r["t"] = float(t)
    seen = lambda *n: all(V[MP[k]] >= MIN_VIS for k in n)            # noqa: E731
    p = lambda n: W[MP[n]]                                          # noqa: E731
    for s in ("left", "right"):
        k = s[0]
        sh, el, wr, hi, kn, an = (f"{s}_{n}" for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
        if seen(sh, el, wr):
            r[f"elbow_{k}"] = _angle(p(sh) - p(el), p(wr) - p(el))
        if seen(hi, sh, el):
            r[f"upper_{k}"] = _angle(p(hi) - p(sh), p(el) - p(sh))
        if seen(sh, hi, kn):
            r[f"hip_{k}"] = _angle(p(sh) - p(hi), p(kn) - p(hi))
        if seen(hi, kn, an):
            r[f"knee_{k}"] = _angle(p(hi) - p(kn), p(an) - p(kn))
        if seen(sh, hi, an):
            r[f"leg_{k}"] = _angle(p(sh) - p(hi), p(an) - p(hi))
        for g, names in (("arm", (sh, el, wr)), ("leg", (hi, kn, an))):
            z = [W[MP[n], 2] for n in names if V[MP[n]] >= MIN_VIS]
            if z:
                r[f"z_{g}_{k}"] = float(np.mean(z))
        if min(V[MP[n]] for n in (sh, hi, kn)) >= COUNT_VIS:
            r[f"c_hip_{k}"] = _angle(p(sh) - p(hi), p(kn) - p(hi))
        if min(V[MP[n]] for n in (sh, el, wr)) >= COUNT_VIS:
            r[f"c_elbow_{k}"] = _angle(p(sh) - p(el), p(wr) - p(el))
    ends = ("left_elbow", "left_shoulder", "right_elbow", "right_shoulder")
    if min(V[MP[n]] for n in ends) >= COUNT_VIS:
        r["c_arms"] = _angle(p(ends[0]) - p(ends[1]), p(ends[2]) - p(ends[3]))
    both_sh, both_hip = seen("left_shoulder", "right_shoulder"), seen("left_hip", "right_hip")
    if both_sh and seen("left_elbow", "right_elbow"):
        r["arms"] = _angle(p("left_elbow") - p("left_shoulder"), p("right_elbow") - p("right_shoulder"))
    if both_sh:
        d = p("left_shoulder") - p("right_shoulder")
        r["view"] = math.degrees(math.atan2(abs(d[2]), math.hypot(d[0], d[1])))
    trunk = NAN
    if both_sh and both_hip:
        ms, mh = (p("left_shoulder") + p("right_shoulder")) / 2, (p("left_hip") + p("right_hip")) / 2
        v = ms - mh
        trunk = float(np.linalg.norm(v))
        r["lean"] = _angle(v, np.array([0.0, -1.0, 0.0]))
        hands = [p(f"{s}_wrist") for s in ("left", "right") if seen(f"{s}_wrist")]
        if trunk > 1e-6:
            if hands:
                r["hand_h"] = float((ms[1] - np.mean([h[1] for h in hands])) / trunk)
            for s in ("left", "right"):
                if seen(f"{s}_wrist", f"{s}_ankle", f"{s}_foot_index"):
                    foot = (p(f"{s}_ankle") + p(f"{s}_foot_index")) / 2
                    q = (p(f"{s}_wrist") - foot)[[0, 2]]
                    r[f"bar_{s[0]}"] = float(np.hypot(*q) / trunk)
    if both_sh and seen("left_wrist", "right_wrist"):
        w = float(np.linalg.norm(p("left_shoulder") - p("right_shoulder")))
        if w > 1e-6:
            r["hand_gap"] = float(np.linalg.norm(p("left_wrist") - p("right_wrist")) / w)
    if img is not None:
        I = np.asarray(img, float) * np.array([aspect or DEFAULT_ASPECT, 1.0])
        q = lambda n: [I[MP[f"{s}_{n}"]] for s in ("left", "right") if V[MP[f"{s}_{n}"]] >= MIN_VIS]   # noqa: E731
        S, H, A = q("shoulder"), q("hip"), q("wrist")
        if S:
            r["sh_y"] = float(np.mean([x[1] for x in S]))
        if H:
            r["hip_y"] = float(np.mean([x[1] for x in H]))
        if A:
            r["hand_y"] = float(np.mean([x[1] for x in A]))
        ids = [MP[f"{s}_{n}"] for n in ("shoulder", "wrist") for s in ("left", "right")]
        if both_sh and both_hip and min(V[ids]) >= MIN_VIS:
            y = [float(I[i][1]) for i in ids]
            size = abs(float(I[MP["left_hip"]][1] + I[MP["right_hip"]][1]) - y[0] - y[1]) / 2
            if size > 1e-6:
                r["hand_dy"] = abs((y[2] - y[0]) - (y[3] - y[1])) / size
        if V[MP["nose"]] >= MIN_VIS:
            r["nose_y"] = float(I[MP["nose"], 1])
        if S and H:
            a, b = np.mean(S, 0), np.mean(H, 0)
            r["mid_x"], r["mid_y"] = (float(x) for x in (a + b) / 2)
            r["torso"] = float(np.linalg.norm(a - b))
        if len(S) == 2:
            r["width"] = float(np.linalg.norm(S[0] - S[1]))
    return tuple(r[n] for n in NAMES)


def view_name(angle: float) -> str:
    if not math.isfinite(angle):
        return "not_assessable"
    return "front" if angle < VIEW_FRONT else "side" if angle > VIEW_SIDE else "diagonal"


def finite(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v[np.isfinite(v)]


def median(v) -> float:
    v = finite(v)
    return float(np.median(v)) if len(v) else NAN


def spread(v, lo: float = 5, hi: float = 95, need: int = 8) -> float:
    """Robust range (p95 - p5); NaN with fewer than `need` values."""
    v = finite(v)
    return float(np.percentile(v, hi) - np.percentile(v, lo)) if len(v) >= need else NAN


def smooth(v, k: int = 5) -> np.ndarray:
    """k-sample running median that skips NaN, so one bad frame decides nothing."""
    v = np.asarray(v, float)
    n, h = len(v), k // 2
    if n == 0:
        return v
    P = np.pad(v, h, constant_values=np.nan)
    M = np.stack([P[i:i + n] for i in range(k)])
    out = np.full(n, np.nan)
    ok = np.isfinite(M).any(0)
    out[ok] = np.nanmedian(M[:, ok], axis=0)
    return out
