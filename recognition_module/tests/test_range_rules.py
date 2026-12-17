"""Lateral raise and pushdown: too low, too high and not straightened are not counted; evenness comes from the picture."""
import numpy as np
import pytest

from src.form_rules.curl import COL, COLS, _rules
from src.form_rules.grade import grade
from src.form_rules.measures import COL as M, NAMES
from src.live.cycle_counter import CycleCounter

UP = np.sin(np.linspace(0, np.pi, 20))


def raise_rep(angle, hand, uneven=0.05, three_d=0.0):
    a = np.full((20, len(COLS)), np.nan)
    a[:, 0] = np.arange(20) / 8
    a[:, COL["view"]] = 5
    a[:, COL["upper_l"]], a[:, COL["upper_r"]] = 35 + (angle - 35) * UP, 35 + (angle - three_d - 35) * UP
    a[:, COL["hand_h"]] = -1 + (hand + 1) * UP
    a[:, COL["hand_dy"]] = uneven * UP
    return grade("lateral_raise", a, "left", COL, _rules("lateral_raise"))


@pytest.mark.parametrize("kw, kind, failed", [
    (dict(angle=110, hand=0.0), "valid_full", []),
    (dict(angle=110, hand=0.0, three_d=42), "valid_full", []),                  # the user's even reps: only the depth differs
    (dict(angle=110, hand=0.0, uneven=0.4), "form_failed", ["LR3"]),
    (dict(angle=80, hand=-0.3), "partial", ["LR4"]),
    (dict(angle=130, hand=0.3), "partial", ["LR1"])])
def test_lateral_raise(kw, kind, failed):
    g = raise_rep(**kw)
    assert (g["type"], g["failed"]) == (kind, failed)


@pytest.mark.parametrize("top, kind", [(125.7, "partial"), (132, "form_failed"), (143, "valid_full")])
def test_pushdown(top, kind):
    a = np.full((20, len(COLS)), np.nan)
    a[:, 0] = np.arange(20) / 8
    a[:, COL["view"]], a[:, COL["elbow_l"]] = 75, 85 + (top - 85) * np.clip(1.3 * UP, 0, 1)
    assert grade("tricep_pushdown", a, "left", COL, _rules("tricep_pushdown"))["type"] == kind


def test_half_raise_is_seen():
    c = CycleCounter("lateral_raise", gate=False)
    for i in range(400):
        r = np.full(len(NAMES), np.nan)
        r[0] = i / 15
        size = 1.0 if i < 200 else 0.4                      # four full raises, then half ones
        r[M["hand_h"]] = -1 + size * (0.5 - 0.5 * np.cos(2 * np.pi * i / 50))
        c.add(r)
    c.finish()
    assert c.count == 8
