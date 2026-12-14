import numpy as np
import pytest

from src.live.movement_guard import moved, rep_frames, rep_swing
from src.research.skeleton_layout import MP


def body(t, elbow_deg, vis=1.0, jitter=None):
    """Upright body; both elbows at elbow_deg (180 = straight)."""
    w = np.zeros((33, 3))
    for s, x in (("left", .2), ("right", -.2)):
        for j, y in (("shoulder", 1.4), ("elbow", 1.1), ("hip", .9), ("knee", .5), ("ankle", .1)):
            w[MP[f"{s}_{j}"]] = (x, y, 0)
        a = np.radians(180 - elbow_deg)
        w[MP[f"{s}_wrist"]] = w[MP[f"{s}_elbow"]] + .25 * np.array([0, -np.cos(a), np.sin(a)])
    if jitter is not None:
        w = w + jitter
    return {"t": t, "present": True, "world": w, "vis": np.full(33, vis)}


def curl(fps, amp, T=6.0, period=2.0):
    return [body(t, 170 - amp / 2 * (1 - np.cos(2 * np.pi * t / period))) for t in np.arange(0, T, 1 / fps)]


@pytest.mark.parametrize("fps", [5, 14, 30])
def test_real_rep_passes_and_small_sway_does_not(fps):
    s = rep_swing(curl(fps, 110), 2.0, 4.0)
    assert s[0].endswith("_elbow") and 70 < s[1] <= 110 and moved(s)
    assert not moved(rep_swing(curl(fps, 12), 2.0, 4.0))


@pytest.mark.parametrize("fps", [5, 14])
def test_standing_still_with_landmark_jitter(fps):
    rng = np.random.default_rng(0)
    fr = [body(t, 165, jitter=rng.normal(0, .004, (33, 3))) for t in np.arange(0, 20, 1 / fps)]
    assert not any(moved(rep_swing(fr, t, t + 1.2)) for t in np.arange(1, 18, .7))


def test_unmeasurable_rep_does_not_count():
    assert rep_swing([dict(f, vis=np.full(33, .3)) for f in curl(30, 110)], 2.0, 4.0) is None
    assert rep_swing([], 2.0, 4.0) is None and not moved(None)
    half = curl(10, 110)
    for f in half[::3] + half[1::3]:                    # valid in a third of the frames
        f["vis"] = np.full(33, .3)
    assert rep_swing(half, 2.0, 4.0) is None


def test_only_the_rep_and_its_neighbours_are_used():
    fr = curl(10, 110)
    used = rep_frames(fr, 2.0, 3.0)
    assert used[0]["t"] == pytest.approx(1.6) and used[-1]["t"] == pytest.approx(3.1)
    later = fr + [body(t, 60) for t in np.arange(6, 8, .1)]
    assert rep_swing(later, 2.0, 3.0) == rep_swing(fr, 2.0, 3.0)
    assert rep_swing(fr[::-1], 2.0, 3.0) == rep_swing(fr, 2.0, 3.0)              # arrival order does not matter
    absent = [{"t": 2.55, "present": False, "world": None, "vis": None}]
    assert rep_swing(fr + absent, 2.0, 3.0) == rep_swing(fr, 2.0, 3.0)
    as_json = [dict(f, world=f["world"].tolist(), vis=f["vis"].tolist()) for f in fr]
    assert rep_swing(as_json, 2.0, 3.0) == rep_swing(fr, 2.0, 3.0)


def test_gate_keeps_small_reps_near_big_ones_only():
    from src.live.movement_guard import MovementGate
    big, small = ("left_elbow", 60.0), ("left_elbow", 12.0)
    g = MovementGate()
    got = [g.accept(t, s) for t, s in [(1, small), (3, big), (5, small), (8, None), (8.1, small), (20, small),
                                       (22, ("left_knee", 20.0)), (27, small), (27.5, small)]]
    #        before any big | big | 2 s after | exactly 5 s | 5.1 s | long after | exactly 20 degrees | 5 s | 5.5 s
    assert got == [False, True, True, True, False, False, True, True, False]
    assert g.is_open(26) and not g.is_open(27.1)
