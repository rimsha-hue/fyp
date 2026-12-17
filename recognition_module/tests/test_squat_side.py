"""Squat from the side: a hidden knee must not switch off the chest check; lean is judged against the person's own reps."""
import numpy as np

from src.form_rules.curl import COL, COLS, CurlSet, _rules
from src.form_rules.grade import grade


def rep(t0, lean, knee_seen=True, leg="l", n=11):
    a = np.full((n, len(COLS)), np.nan)
    a[:, 0] = t0 + np.arange(n) * 0.2                     # 5 frames a second, as on a slow laptop
    down = np.sin(np.linspace(0, np.pi, n))
    a[:, COL["view"]] = 75
    a[:, COL["lean"]] = 5 + (lean - 5) * down
    for s in "lr":
        a[:, COL[f"c_hip_{s}"]] = 170 - 90 * down
    k = 170 - 90 * down
    if not knee_seen:
        k[3:9] = np.nan
    a[:, COL[f"knee_{leg}"]] = k
    return a


def run(*reps):
    c = CurlSet()
    c.exercise = "squat"
    c.rows = [tuple(r) for a in reps for r in a]
    c.set_reps([(a[0, 0], a[5, 0], a[-1, 0], None) for a in reps])
    return c.records


def test_chest_checked_with_the_knee_hidden():
    g = grade("squat", rep(0, 60, knee_seen=False), "left", COL, _rules("squat"))
    assert g["type"] == "form_failed" and g["failed"] == ["SQ3"] and g["checks"]["SQ1"]["status"] == "not_assessable"
    g = grade("squat", rep(0, 25, knee_seen=False), "left", COL, _rules("squat"))
    assert g["type"] == "unverified" and not g["failed"]   # depth not seen: never called clean


def test_other_leg_used_after_turning_round():
    g = grade("squat", rep(0, 25, leg="r"), "left", COL, _rules("squat"))
    assert g["side"] == "right" and g["type"] == "valid_full"


def test_lean_against_own_reps():
    assert [r["failed"] for r in run(rep(0, 30), rep(3, 31), rep(6, 46))] == [[], [], ["SQ3"]]
    assert [r["failed"] for r in run(rep(0, 44), rep(3, 46), rep(6, 45))] == [[], [], []]       # leans like this every time
    assert run(rep(0, 56))[0]["failed"] == ["SQ3"]          # too far for anyone
