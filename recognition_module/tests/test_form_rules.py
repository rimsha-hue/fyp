import numpy as np

from demo_app.backend.form_hooks import RuleFormScorer
from src.form_rules.engine import FormRuleEngine
from src.research.skeleton_layout import MP


def frame(elbow=120.0, knee=90.0, view="side", visibility=1.0):
    world = np.zeros((33, 3), dtype=np.float32)
    img = np.zeros((33, 2), dtype=np.float32)
    vis = np.full(33, visibility, dtype=np.float32)

    world[MP["mid_hip"] if "mid_hip" in MP else MP["left_hip"]] = 0

    world[MP["left_shoulder"]] = [-0.25, 0.8, 0.0]
    world[MP["right_shoulder"]] = [0.25, 0.8, 0.0]
    world[MP["left_hip"]] = [-0.20, 0.0, 0.0]
    world[MP["right_hip"]] = [0.20, 0.0, 0.0]
    world[MP["left_knee"]] = [-0.20, -0.5, 0.0]
    world[MP["right_knee"]] = [0.20, -0.5, 0.0]
    world[MP["left_ankle"]] = [-0.20, -1.0, 0.0]
    world[MP["right_ankle"]] = [0.20, -1.0, 0.0]

    shoulder = world[MP["left_shoulder"]]
    elbow_point = shoulder + np.array([0.0, -1.0, 0.0])
    wrist = elbow_point + np.array([
        np.sin(np.radians(elbow)),
        -np.cos(np.radians(elbow)),
        0.0,
    ])
    world[MP["left_elbow"]] = elbow_point
    world[MP["left_wrist"]] = wrist

    world[MP["right_elbow"]] = [0.25, 0.0, 0.0]
    world[MP["right_wrist"]] = [0.25, -0.5, 0.0]

    if view == "side":
        img[MP["left_shoulder"]] = [0.50, 0.20]
        img[MP["right_shoulder"]] = [0.52, 0.30]
    elif view == "diagonal":
        img[MP["left_shoulder"]] = [0.50, 0.20]
        img[MP["right_shoulder"]] = [0.57, 0.27]
    else:
        img[MP["left_shoulder"]] = [0.40, 0.20]
        img[MP["right_shoulder"]] = [0.60, 0.21]
    for name in ("left_elbow", "right_elbow", "left_wrist", "right_wrist",
                 "left_knee", "right_knee", "left_ankle", "right_ankle",
                 "left_hip", "right_hip"):
        img[MP[name]] = [0.5, 0.5]

    return {"present": True, "world": world, "img": img, "vis": vis, "t": 0.0}


def moving_frames(exercise="squat", view="side", low_visibility=False):
    frames = []
    for t, elbow in enumerate((150.0, 120.0, 90.0, 120.0, 150.0)):
        knee = 150.0 - 60.0 * (1.0 - abs(t - 2) / 2.0)
        item = frame(elbow=elbow, knee=knee, view=view,
                     visibility=0.0 if low_visibility else 1.0)
        item["t"] = float(t)
        frames.append(item)
    return frames


def test_curl_pass_fail_and_not_assessable():
    engine = FormRuleEngine()
    frames = moving_frames("barbell_biceps_curl", "side")
    results = engine.evaluate_rep(
        "barbell_biceps_curl", frames, 0.0, 2.0, 4.0,
        recognition_status="ok", recognition_confidence=0.9,
    )
    assert [check for check, _, _ in results] == ["BC1", "BC2", "BC3", "BC4"]
    assert all(status in ("pass", "fail", "not_assessable") for _, status, _ in results)

    hidden = moving_frames("barbell_biceps_curl", "side", low_visibility=True)
    hidden_results = engine.evaluate_rep(
        "barbell_biceps_curl", hidden, 0.0, 2.0, 4.0,
    )
    assert all(status == "not_assessable" for _, status, _ in hidden_results)


def test_pushup_supports_side_and_diagonal_but_pu1_is_side_only():
    engine = FormRuleEngine()
    side = moving_frames("push_up", "side")
    side_results = engine.evaluate_rep("push_up", side, 0.0, 2.0, 4.0)
    assert [check for check, _, _ in side_results] == ["PU1", "PU2", "PU3"]

    diagonal = moving_frames("push_up", "diagonal")
    diagonal_results = engine.evaluate_rep("push_up", diagonal, 0.0, 2.0, 4.0)
    pu1 = dict((check, (status, value)) for check, status, value in diagonal_results)["PU1"]
    assert pu1[0] == "not_assessable"


def test_squat_view_and_movement_rules():
    engine = FormRuleEngine()
    side = moving_frames("squat", "side")
    side_results = engine.evaluate_rep("squat", side, 0.0, 2.0, 4.0)
    assert [check for check, _, _ in side_results] == ["SQ1", "SQ2", "SQ3", "SQ4", "SQ5"]
    side_by_check = {check: status for check, status, _ in side_results}
    assert side_by_check["SQ2"] == "not_assessable"

    front = moving_frames("squat", "front")
    front_results = engine.evaluate_rep("squat", front, 0.0, 2.0, 4.0)
    front_by_check = {check: status for check, status, _ in front_results}
    assert front_by_check["SQ1"] == "not_assessable"


def test_uncertain_recognition_is_not_assessable():
    engine = FormRuleEngine()
    frames = moving_frames("push_up", "side")
    for item, t in zip(frames, range(5)):
        item["t"] = float(t)
    results = engine.evaluate_rep(
        "push_up", frames, 0.0, 2.0, 4.0,
        recognition_status="uncertain", recognition_confidence=0.9,
    )
    assert all(status == "not_assessable" for _, status, _ in results)


def test_movement_below_twenty_degrees_is_not_assessable():
    engine = FormRuleEngine()
    frames = [frame(elbow=120.0) for _ in range(5)]
    for item, t in zip(frames, range(5)):
        item["t"] = float(t)
    results = engine.evaluate_rep("push_up", frames, 0.0, 2.0, 4.0)
    assert all(status == "not_assessable" for _, status, _ in results)


def test_rule_form_scorer_returns_form_result_contract():
    scorer = RuleFormScorer()
    frames = moving_frames("squat", "side")
    result = scorer.score_rep(
        set_id=7,
        rep_idx=2,
        exercise="squat",
        frames=frames,
        recognition_status="ok",
        recognition_confidence=0.9,
    )
    assert result["type"] == "form"
    assert result["set_id"] == 7
    assert result["rep_idx"] == 2
    assert [rule[0] for rule in result["rules"]] == ["SQ1", "SQ2", "SQ3", "SQ4", "SQ5"]


def test_rule_form_scorer_returns_live_form_feedback():
    scorer = RuleFormScorer()
    frames = moving_frames("push_up", "side")
    result = scorer.score_live(
        set_id=9,
        exercise="push_up",
        frames=frames,
        recognition_status="ok",
        recognition_confidence=0.9,
    )
    assert result["type"] == "form"
    assert result["set_id"] == 9
    assert result["rep_idx"] == 0
    assert [rule[0] for rule in result["rules"]] == ["PU1", "PU2", "PU3"]
