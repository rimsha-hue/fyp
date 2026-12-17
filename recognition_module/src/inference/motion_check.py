"""Second opinion on the model's label from what the model cannot see (Stage 18).

The model's input is centred on the hips. Two things are therefore invisible to it:
  - whether the body moves past the hands (pull-up) or the hands past the body (overhead press, lat pulldown). Both look like
    "hands above the head come closer and go away again". Overhead press and pulldown are not among the 10 classes, so without
    this check they are called pull_up;
  - movements outside the 10 classes in general: the model always answers with one of its 10 labels.

`check` gets the label of one window and the shape of the same window (src/live/rep_shape.shape). It can keep the label, swap
squat <-> deadlift, or contradict it (the caller then reports "not sure"). It never invents another exercise. Features that are
not visible are no evidence. Limits: tuned on people of folds 0-2, results/stage_18_live_fixes/README.md.
"""
from __future__ import annotations

import numpy as np

from src.live.rep_shape import shape

WINDOW_S = 3.0            # the recognizer's own buffer
MIN_ROWS = 8

PULL_UP, SQUAT, DEADLIFT, PUSH_UP = "pull_up", "squat", "deadlift", "push_up"

OVERHEAD = "hands move, body does not: overhead press or pulldown, not a pull-up"
LIMITS = {
    "pull_up_hand_share": 0.68,       # more than this share of the movement is done by the hands ...
    "pull_up_hand_move": 0.5,         # ... and they really move (trunk lengths)
    "deadlift_hand_h": -0.75,         # deadlift: hands hang at least this far below the shoulders (trunk lengths)
    "deadlift_lean": 35.0,            # ... and the trunk leans at least this far forward at the bottom
    "squat_lean": 75.0,               # squat: trunk never this far forward while ...
    "squat_hand_h": -0.95,            # ... the arms hang straight down
    "leg_work": 45.0,                 # hips or knees bend at least this much: a squat or a deadlift is really going on
    "push_up_lean": 40.0,             # push-up: the trunk is not upright
}


def check(label: str, f: dict) -> tuple:
    """-> (label, reason). reason "" = nothing speaks against the label. label None = contradicted."""
    L = LIMITS
    if label == PULL_UP and f["hand_share"] > L["pull_up_hand_share"] and f["hand_move"] > L["pull_up_hand_move"]:
        return None, OVERHEAD
    if label == DEADLIFT and f["hip_rom"] > L["leg_work"] and f["knee_rom"] > L["leg_work"]:
        if f["hand_h"] > L["deadlift_hand_h"] or f["lean_max"] < L["deadlift_lean"]:
            return SQUAT, "hands are up or the trunk is upright: squat, not deadlift"
    if label == SQUAT and f["hip_rom"] > L["leg_work"] and f["lean_max"] > L["squat_lean"] and f["hand_h"] < L["squat_hand_h"]:
        return DEADLIFT, "trunk bent over with hanging arms: deadlift, not squat"
    if label == PUSH_UP and f["lean_max"] < L["push_up_lean"]:
        return None, "the body is upright: not a push-up"
    return label, ""


def apply(res: dict | None, classes: list, rows: list) -> dict | None:
    """One StreamRecognizer.compute() result after the check. rows = measure() rows of the last WINDOW_S seconds.
    Swap: the two probabilities change places. Contradicted: res["contradicted"] = the reason."""
    if not res or res.get("status") != "ok" or len(rows) < MIN_ROWS:
        return res
    p = res["p"]
    k = int(p.argmax())
    label, why = check(classes[k], shape(np.array(rows, float)))
    if label is None:
        return {**res, "contradicted": why}
    if label != classes[k]:
        p, j = p.copy(), classes.index(label)
        p[[k, j]] = p[[j, k]]
        return {**res, "p": p, "swapped": why}
    return res


class Recent:
    """measure() rows of the last WINDOW_S seconds, also when frames arrive slightly out of order."""

    def __init__(self):
        self.rows: list = []

    def add(self, row: tuple) -> None:
        self.rows.append(row)
        if len(self.rows) > 1 and row[0] < self.rows[-2][0]:
            self.rows.sort(key=lambda r: r[0])
        cut = self.rows[-1][0] - 2 * WINDOW_S
        while self.rows[0][0] < cut:
            self.rows.pop(0)

    def until(self, t: float) -> list:
        return [r for r in self.rows if t - WINDOW_S < r[0] <= t + 1e-3]
