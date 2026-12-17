"""What a movement looks like, as a few numbers that tell the exercises apart (one value per rep or per window).

The recognition model works on hip-centred skeletons: it cannot see whether the body moves past the hands (pull-up, dip) or the
hands past the body (overhead press, pulldown). `sh_move`, `hip_move`, `hand_move` and `hand_share` come from the picture and
can.
"""
from __future__ import annotations

import math

import numpy as np

from src.form_rules.measures import COL, NAN, finite, median

FEATURES = ("lean", "lean_max", "lean_rom", "hand_h", "hand_lo", "hand_hi", "elbow", "elbow_min", "elbow_rom", "upper", "upper_max",
            "upper_rom", "knee_min", "knee_rom", "hip_min", "hip_rom", "arms_rom", "sh_move", "hip_move", "hand_move",
            "hand_share")


def _pc(v, p: float, need: int = 3) -> float:
    v = finite(v)
    return float(np.percentile(v, p)) if len(v) >= need else NAN


def _pair(a: np.ndarray, name: str) -> np.ndarray:
    """Mean of the left and right column (the visible one if only one is)."""
    P = a[:, [COL[f"{name}_l"], COL[f"{name}_r"]]]
    n = np.isfinite(P).sum(1)
    return np.where(n > 0, np.nansum(P, 1) / np.maximum(n, 1), np.nan)


def shape(a: np.ndarray) -> dict:
    """a = rows of src/form_rules/measures.measure. NaN where too little was visible."""
    c = lambda n: a[:, COL[n]]                                        # noqa: E731
    rom = lambda v: _pc(v, 95) - _pc(v, 5)                            # noqa: E731
    e, u, k, h = (_pair(a, n) for n in ("elbow", "upper", "knee", "c_hip"))
    size = np.nanmax([median(c("torso")), median(c("width")), 1e-6])
    move = {n: rom(c(y)) / size for n, y in (("sh_move", "sh_y"), ("hip_move", "hip_y"), ("hand_move", "hand_y"))}
    s = move["hand_move"] + move["sh_move"]
    return {"lean": _pc(c("lean"), 50), "lean_max": _pc(c("lean"), 95), "lean_rom": rom(c("lean")),
            "hand_h": _pc(c("hand_h"), 50), "hand_lo": _pc(c("hand_h"), 5), "hand_hi": _pc(c("hand_h"), 95),
            "elbow": _pc(e, 50), "elbow_min": _pc(e, 5), "elbow_rom": rom(e),
            "upper": _pc(u, 50), "upper_max": _pc(u, 95), "upper_rom": rom(u),
            "knee_min": _pc(k, 5), "knee_rom": rom(k), "hip_min": _pc(h, 5), "hip_rom": rom(h), "arms_rom": rom(c("c_arms")),
            **move, "hand_share": move["hand_move"] / s if math.isfinite(s) and s > 0.15 else NAN}
