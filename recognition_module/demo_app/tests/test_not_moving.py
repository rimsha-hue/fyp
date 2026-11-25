"""'Not moving' rule (joint speed, NOT the model): units, a still person, a real
exercise clip, and that reps pause. Model on cuda:0, landmarks from v2 JSONs.

  .venv\\Scripts\\python.exe -m pytest demo_app/tests/test_not_moving.py
"""
from __future__ import annotations

import numpy as np
import pytest

from demo_app.backend import REPO
from demo_app.backend.pose import PoseResult
from demo_app.backend.recognizer import Recognizer, motion_speed
from demo_app.backend.session import Session
from demo_app.backend.settings import demo_config
from src.research.quality import gate_clip

CLIP = "barbell_biceps_curl/barbell biceps curl_44"     # fold-2 validation clip
FPS = 30.0


@pytest.fixture(scope="module")
def rec():
    return Recognizer(device="cuda:0")


@pytest.fixture(scope="module")
def poses(rec):
    g = gate_clip(REPO / rec.dcfg.skeletons_root / CLIP, rec.dcfg.quality, selection="pose0")
    return [PoseResult(True, g["img"][i], g["vis"][i], g["world"][i]) if g["present"][i]
            else PoseResult(False) for i in range(len(g["present"]))]


def test_threshold_comes_from_config(rec):
    s = Session(rec)
    assert s.stream.still_thr == demo_config()["stream"]["not_moving"]["threshold"] > 0


def test_speed_units_torso_per_second():
    T, V = 60, 19
    j = np.zeros((T, V, 3))
    j[:, :, 0] = 0.5 * np.arange(T)[:, None] / FPS          # every joint at 0.5 torso/s
    ok = np.ones((T, V), bool)
    assert motion_speed(j, ok, 15, FPS, center=0) == pytest.approx(0.5, rel=1e-6)
    ok[:, 3:] = False                                         # invisible joints are ignored
    j[:, 3:, 0] = 100 * np.arange(T)[:, None]
    assert motion_speed(j, ok, 15, FPS, center=0) == pytest.approx(0.5, rel=1e-6)


def test_still_person_is_not_moving_and_reps_pause(rec, poses):
    s = Session(rec)
    s.start("target", "barbell_biceps_curl", "webcam", set_id=1)
    s.go()
    for k in range(int(6 * FPS)):                 # moving: real curl -> stable
        t = k / FPS
        s.on_pose(t, poses[k % len(poses)], 1)
        s.maybe_predict(t)
    assert s.stream.state["stable"], "precondition: curl stable while moving"
    still = poses[0]
    t0 = 6.0
    for k in range(int(3 * FPS)):                 # then 3 s perfectly still
        t = t0 + k / FPS
        s.on_pose(t, still, 1)
        s.maybe_predict(t)
    st = s.stream.state
    assert st["status"] == "not_moving" and st["stable"] is False and st["label"] is None
    assert st["speed"] is not None and st["speed"] < s.stream.still_thr
    assert len(s.stream.votes) == 0
    assert s._counting_allowed("barbell_biceps_curl") is False
    summ = s.summary()
    assert summ["not_moving_pct"] > 0


def test_real_exercise_is_not_flagged(rec, poses):
    s = Session(rec)
    s.start("auto", None, "webcam", set_id=1)
    s.go()
    states = []
    for k in range(len(poses)):
        t = k / FPS
        s.on_pose(t, poses[k], 1)
        st = s.maybe_predict(t)
        if st is not None and st["status"] in ("ok", "not_moving"):
            states.append(st)
    assert states and all(st["status"] == "ok" for st in states)
    assert all(st["speed"] > s.stream.still_thr for st in states)
