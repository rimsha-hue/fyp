"""R3b: short-clip angle fallback and per-class prom_frac (synthetic data only)."""
import numpy as np
import pytest

from src.live.contracts import SetEvent
from src.live.counters_r3b import PerClassPeriodicityCounter, angle_fallback_count, main_signal
from src.research.skeleton_layout import MP


def clip(elbow_deg, fps=30.0, vis=1.0):
    """Frames of a standing body whose left elbow follows `elbow_deg`; everything else is still."""
    pts = {"shoulder": (0.0, 1.4), "elbow": (0.0, 1.1), "wrist": (0.0, 0.8), "hip": (0.0, 0.9), "knee": (0.0, 0.5),
           "ankle": (0.0, 0.1)}
    out = []
    for i, d in enumerate(elbow_deg):
        w = np.zeros((33, 3))
        for side, x in (("left", 0.2), ("right", -0.2)):
            for n, (z, y) in pts.items():
                w[MP[f"{side}_{n}"]] = (x, y, z)
        a = np.radians(d)
        w[MP["left_wrist"]] = w[MP["left_elbow"]] + 0.3 * np.array([0.0, np.cos(a), np.sin(a)])
        out.append({"type": "frame", "t": i / fps, "present": True, "world": w.tolist(), "vis": [vis] * 33})
    return out


def reps(n, period_s=2.0, fps=30.0, phase=0.0, amp=50.0):
    t = np.arange(int(n * period_s * fps) + 1) / fps
    return 110 + amp * np.cos(2 * np.pi * t / period_s + phase)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("phase", [0.0, np.pi])         # clip starts extended / flexed
def test_fallback_counts_short_clips(n, phase):
    fr = clip(reps(n, phase=phase))
    assert main_signal(fr)[0] == "left_elbow"
    assert [angle_fallback_count(fr, p) for p in (0.25, 0.35, 0.5)] == [n] * 3


def test_fallback_is_zero_without_movement_or_visibility():
    assert angle_fallback_count(clip(reps(2, amp=5.0)), 0.25) == 0          # 10 degrees < 20
    assert angle_fallback_count(clip(reps(2), vis=0.2), 0.25) == 0
    assert angle_fallback_count([], 0.25) == 0
    assert angle_fallback_count([{"type": "frame", "t": 0.0, "present": False, "world": None, "vis": None}], 0.25) == 0


def test_fallback_survives_missing_frames():
    fr = clip(reps(2))
    for f in fr[20:26]:
        f.update(present=False, world=None, vis=None)
    assert angle_fallback_count(fr, 0.35) == 2


def test_prom_frac_follows_the_label():
    c = PerClassPeriodicityCounter({"leg_raises": 0.15}, prom_frac=0.25, buffer_s=6.0, smooth_frac=0.3)
    c.start(SetEvent(kind="open", set_id=1, t=0.0, label="leg_raises", t_start=0.0), [])
    assert c.prom_frac == 0.15
    c.relabel("squat")
    assert c.prom_frac == 0.25
    c.start(SetEvent(kind="open", set_id=2, t=0.0, label=None, t_start=0.0), [])
    assert c.prom_frac == 0.25
