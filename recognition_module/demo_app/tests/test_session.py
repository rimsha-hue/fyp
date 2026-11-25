"""Regression tests for the /code-review findings on the session / streaming
logic (numbers = finding numbers). Real model on cuda:0, landmarks from a
fold-2 validation clip's v2 JSONs (no MediaPipe needed).

  .venv\\Scripts\\python.exe -m pytest demo_app/tests/test_session.py
"""
from __future__ import annotations

import numpy as np
import pytest

from demo_app.backend import REPO
from demo_app.backend.pose import PoseResult
from demo_app.backend.recognizer import Recognizer
from demo_app.backend.session import Session
from src.research.quality import gate_clip

CLIP = "barbell_biceps_curl/barbell biceps curl_44"     # fold-2 validation clip
FPS = 30.0
NO_POSE = PoseResult(False)


@pytest.fixture(scope="module")
def rec():
    return Recognizer(device="cuda:0")


@pytest.fixture(scope="module")
def poses(rec):
    g = gate_clip(REPO / rec.dcfg.skeletons_root / CLIP, rec.dcfg.quality, selection="pose0")
    return [PoseResult(True, g["img"][i], g["vis"][i], g["world"][i]) if g["present"][i]
            else NO_POSE for i in range(len(g["present"]))]


def feed(sess, poses, t0, seconds, set_id=None, predict=True):
    """Feed the clip (looped) from stream time t0 for `seconds`; returns states."""
    out = []
    n = int(seconds * FPS)
    for k in range(n):
        t = t0 + k / FPS
        if sess.on_pose(t, poses[k % len(poses)], set_id) is None:
            continue
        if predict:
            st = sess.maybe_predict(t)
            if st is not None:
                out.append(st)
    return out


def test_1_summary_time_resets_between_sets(rec):
    s = Session(rec)
    s.start("auto", None, "upload", set_id=1)
    s.go()
    for t in (0.0, 20.0, 40.0):
        s.on_pose(t, NO_POSE, 1)
    assert s.summary()["seconds"] == 40.0
    s.start("auto", None, "upload", set_id=2)      # upload replayed: timestamps restart at 0
    s.go()
    for t in (0.0, 5.0, 10.0):
        s.on_pose(t, NO_POSE, 2)
    assert s.summary()["seconds"] == 10.0          # was ~40 s before the fix


def test_2_frames_of_previous_set_are_dropped(rec, poses):
    s = Session(rec)
    s.start("target", "barbell_biceps_curl", "upload", set_id=1)
    s.go()
    feed(s, poses, 0.0, 20.0, set_id=1, predict=False)
    s.start("target", "barbell_biceps_curl", "upload", set_id=2)   # video rewound to 0
    s.go()
    # frames of set 1 still in flight (t ~ 20 s) arrive after the restart
    assert s.on_pose(20.03, poses[0], 1) is None
    assert s.on_pose(20.07, poses[1], 1) is None
    assert s.stream.first_t is None and s.stream.last_pred_t is None
    states = feed(s, poses, 0.0, 4.0, set_id=2)
    assert any(st["status"] == "ok" for st in states), "new set got no predictions"
    assert s.stream.first_t == 0.0


def test_3_no_body_clears_votes_and_pauses_reps(rec, poses):
    s = Session(rec)
    s.start("target", "barbell_biceps_curl", "webcam", set_id=1)
    s.go()
    states = feed(s, poses, 0.0, 6.0, set_id=1)
    assert states[-1]["stable"], "precondition: curl must be stable on its own clip"
    t = 6.0
    for k in range(int(3.0 * FPS)):                      # 3 s with nobody in view
        t = 6.0 + k / FPS
        s.on_pose(t, NO_POSE, 1)
        s.maybe_predict(t)
    st = s.stream.state
    assert st["status"] == "no_body" and st["stable"] is False and st["label"] is None
    assert len(s.stream.votes) == 0 and s.stream.voted_run == (None, 0)
    assert s._counting_allowed("barbell_biceps_curl") is False
    # back in view: needs stable_votes fresh predictions before counting again
    st2 = s.maybe_predict(t + 0.6)
    assert st2 is None or not st2.get("stable")


def test_7_compute_reads_only_its_snapshot(rec, poses):
    s = Session(rec)
    s.start("auto", None, "webcam", set_id=1)
    feed(s, poses, 0.0, 3.0, set_id=1, predict=False)
    snap = s.stream.snapshot(3.0)
    before = s.stream.compute(snap)
    feed(s, poses[::-1], 3.0, 1.0, set_id=1, predict=False)   # frames keep arriving
    after = s.stream.compute(snap)
    assert before["status"] == after["status"] == "ok"
    np.testing.assert_array_equal(before["p"], after["p"])


def test_9_paused_counter_forgets_its_signal(rec):
    s = Session(rec)
    s.start("target", "barbell_biceps_curl", "webcam", set_id=1)
    rc = s.counters["barbell_biceps_curl"]
    rc.step(0.0, 150.0)                       # reaches the rest zone -> 'ready'
    assert rc.phase == "ready" and rc.ema is not None
    assert s._counting_allowed("barbell_biceps_curl") is False     # not stable
    assert rc.phase == "wait_rest" and rc.ema is None and rc.last_t is None


@pytest.mark.parametrize("mode,source,thr", [("Auto", "webcam", None), ("auto", "camera", None),
                                             ("auto", "webcam", float("nan")),
                                             ("auto", "webcam", 1.5)])
def test_10_start_rejects_bad_values(rec, mode, source, thr):
    s = Session(rec)
    with pytest.raises(ValueError):
        s.start(mode, None, source, thr)
    assert s.phase == "idle"                  # nothing changed
