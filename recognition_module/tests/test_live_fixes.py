"""Stage 18: full-cycle rep counter, motion check, form rules of all 10 exercises. Synthetic skeletons, no model, no data."""
import math

import numpy as np
import pytest

from src.form_rules.curl import COL, COLS, CurlSet, frame_row
from src.form_rules.engine import FormRuleEngine, _load_rules
from src.form_rules.grade import MAIN, MEASURES, cue_of, grade
from src.form_rules.measures import measure, view_name
from src.inference import motion_check
from src.live.cycle_counter import CycleCounter, config
from src.live.rep_shape import FEATURES, shape
from src.research.skeleton_layout import MP

ALL = ["barbell_biceps_curl", "chest_fly_machine", "deadlift", "lateral_raise", "leg_raises", "pull_up", "push_up", "squat",
       "tricep_dips", "tricep_pushdown"]
NONE = dict.fromkeys(FEATURES, float("nan"))


def body(elbow=170.0, upper=10.0, knee=175.0, lean=3.0, turn=0.0, size=1.0, cx=0.5, hands_fixed=False):
    """Standing person, MediaPipe axes (x right, y DOWN, z away). -> world (33, 3), img (33, 2), vis (33,)"""
    W = np.zeros((33, 3))
    r = math.radians
    W[MP["left_hip"]], W[MP["right_hip"]] = [0.12, 0, 0], [-0.12, 0, 0]
    trunk = 0.5 * np.array([0, -math.cos(r(lean)), -math.sin(r(lean))])
    k = r((180 - knee) / 2)
    for s, x in (("left", 1), ("right", -1)):
        sh = W[MP[f"{s}_shoulder"]] = trunk + [0.18 * x, 0, 0]
        W[MP[f"{s}_knee"]] = W[MP[f"{s}_hip"]] + 0.42 * np.array([0, math.cos(k), -math.sin(k)])
        W[MP[f"{s}_ankle"]] = W[MP[f"{s}_knee"]] + 0.42 * np.array([0, math.cos(k), math.sin(k)])
        W[MP[f"{s}_foot_index"]] = W[MP[f"{s}_ankle"]] + [0, 0.03, -0.15]
        W[MP[f"{s}_heel"]] = W[MP[f"{s}_ankle"]] + [0, 0.03, 0.05]
        u, f = r(upper), r(upper) + r(180 - elbow)
        W[MP[f"{s}_elbow"]] = sh + 0.3 * np.array([0, math.cos(u), -math.sin(u)])
        W[MP[f"{s}_wrist"]] = W[MP[f"{s}_elbow"]] + 0.27 * np.array([0, math.cos(f), -math.sin(f)])
    W[MP["nose"]] = trunk * 1.35
    c, s_ = math.cos(r(turn)), math.sin(r(turn))
    V = W @ np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]).T
    foot = V[MP["left_ankle"], 1]
    img = np.stack([cx + size * 0.4 * V[:, 0], 0.9 + size * 0.4 * (V[:, 1] - foot)], 1)         # feet stay on the floor
    if hands_fixed:
        img[:, 1] -= img[MP["left_wrist"], 1] - 0.15
    return V, img, np.ones(33)


def wave(t, period=2.0):
    """0 at rest, 1 at the working position."""
    return (1 - math.cos(2 * math.pi * t / period)) / 2


def run(exercise, pose, seconds, fps=15, noise=0.0, preds=None, **kw):
    rng, c = np.random.default_rng(0), CycleCounter(exercise, **kw)
    for i in range(int(seconds * fps)):
        W, I, V = pose(i / fps)
        c.add(measure(i / fps, True, W + rng.normal(0, noise, W.shape), V, I + rng.normal(0, noise / 3, I.shape), 1.0))
        if preds and i % 8 == 7:
            c.add_prediction(i / fps, preds)
    c.finish()
    return c


curl = lambda t: body(elbow=165 - 110 * wave(t))                               # noqa: E731
squat = lambda t: body(knee=175 - 95 * wave(t), lean=5 + 30 * wave(t))         # noqa: E731


# ---------------------------------------------------------------- counting
@pytest.mark.parametrize("fps", [5, 10, 15, 30])
def test_counts_real_reps_at_any_frame_rate(fps):
    assert run("barbell_biceps_curl", curl, 12.1, fps).count == 6
    assert run("squat", squat, 10.1, fps).count == 5


@pytest.mark.parametrize("exercise", ALL)
def test_standing_still_counts_nothing(exercise):
    assert run(exercise, lambda t: body(), 60, noise=0.008).count == 0


@pytest.mark.parametrize("exercise", ALL)
def test_walking_up_to_the_camera_counts_nothing(exercise):
    """Arms and legs swing while the body doubles in size."""
    walk = lambda t: body(elbow=160 - 22 * wave(t, 1.0), upper=10 + 20 * wave(t, 1.0), knee=172 - 35 * wave(t, 1.0),   # noqa: E731
                          size=1 + t / 4, cx=0.5 + 0.02 * math.sin(6 * t))
    assert run(exercise, walk, 4).count == 0


def test_a_big_movement_while_walking_up_is_refused_with_a_reason():
    c = run("barbell_biceps_curl", lambda t: body(elbow=165 - 90 * wave(t), size=1 + t), 2.0)
    assert c.count == 0 and all(r.why == "moved to another place" for r in c.all_reps)


def test_reps_before_and_after_a_pause_count_and_the_pause_is_not_part_of_a_rep():
    c = run("barbell_biceps_curl", lambda t: curl(t) if t < 4 else curl(0) if t < 12 else curl(t - 12), 16.1)
    assert c.count == 4
    assert max(r.end - r.start for r in c.reps) < 3.0


def test_getting_ready_is_not_a_rep_live_but_a_trimmed_clip_may_start_inside_one():
    half = lambda t: curl(t + 1.0)                                             # noqa: E731  (starts with the arms bent)
    assert run("barbell_biceps_curl", half, 5.1).count == 2
    assert run("barbell_biceps_curl", half, 5.1, trimmed=True).count == 3


def test_another_exercise_does_not_count():
    sure = {"tricep_pushdown": 0.95, "barbell_biceps_curl": 0.02}
    assert run("barbell_biceps_curl", curl, 8.1, preds=sure).count == 0        # the model is sure of another one
    assert run("barbell_biceps_curl", curl, 8.1, preds={"barbell_biceps_curl": 0.9}).count == 4
    assert run("barbell_biceps_curl", curl, 8.1, preds={}).count == 4          # model unsure: the shape fits
    assert run("pull_up", curl, 8.1, preds={}).count == 0                      # model unsure: the shape does not fit
    assert run("squat", squat, 8.1, preds={"deadlift": 0.95}).count == 4       # known mix-up: the shape decides


def test_frames_out_of_order_do_not_matter():
    c, rows = CycleCounter("barbell_biceps_curl"), []
    for i in range(120):
        W, I, V = curl(i / 15)
        rows.append(measure(i / 15, True, W, V, I, 1.0))
    for i in range(0, 120, 2):
        c.add(rows[i + 1])
        c.add(rows[i])
    c.finish()
    assert c.count in (3, 4)


# ---------------------------------------------------------------- recognition
def test_overhead_press_is_not_a_pull_up():
    up = {"hand_hi": 0.8}
    press, pull = {**NONE, **up, "hand_share": 0.9, "hand_move": 1.1}, {**NONE, **up, "hand_share": 0.15, "hand_move": 0.15}
    assert motion_check.check("pull_up", press) == (None, motion_check.OVERHEAD)
    assert motion_check.check("pull_up", pull) == ("pull_up", "")
    assert motion_check.check("pull_up", NONE) == ("pull_up", "")              # nothing visible: no evidence


def test_squat_and_deadlift_are_swapped_only_when_the_movement_says_so():
    legs = {**NONE, "hip_rom": 90, "knee_rom": 80}
    assert motion_check.check("deadlift", {**legs, "hand_h": -0.1, "lean_max": 45})[0] == "squat"
    assert motion_check.check("deadlift", {**legs, "hand_h": -1.1, "lean_max": 70})[0] == "deadlift"
    assert motion_check.check("squat", {**legs, "hand_h": -1.1, "lean_max": 90})[0] == "deadlift"
    assert motion_check.check("squat", {**legs, "hand_h": -0.2, "lean_max": 40})[0] == "squat"


def test_apply_contradicts_or_swaps_the_window():
    press = lambda t: body(upper=100 + 70 * wave(t), elbow=70 + 100 * wave(t))                     # noqa: E731
    rows = [measure(i / 15, True, *(lambda p: (p[0], p[2], p[1]))(press(i / 15)), 1.0) for i in range(45)]
    p = np.full(10, 0.01)
    p[ALL.index("pull_up")] = 0.91
    out = motion_check.apply({"status": "ok", "p": p}, ALL, rows)
    assert out["contradicted"] == motion_check.OVERHEAD
    assert "contradicted" not in motion_check.apply({"status": "ok", "p": p}, ALL, rows[:3])       # too little seen
    assert motion_check.apply({"status": "no_body"}, ALL, rows) == {"status": "no_body"}


def test_hand_share_tells_a_press_from_a_pull_up():
    move = lambda fixed: np.array([measure(i / 15, True, *(lambda p: (p[0], p[2], p[1]))(                              # noqa: E731
        body(upper=100 + 70 * wave(i / 15), elbow=70 + 100 * wave(i / 15), hands_fixed=fixed)), 1.0) for i in range(60)])
    assert shape(move(False))["hand_share"] > 0.9 > 0.2 > shape(move(True))["hand_share"]


# ---------------------------------------------------------------- view
@pytest.mark.parametrize("size", [0.4, 1.0, 1.6])
@pytest.mark.parametrize("turn,name", [(0, "front"), (45, "diagonal"), (85, "side")])
def test_view_does_not_depend_on_the_distance(size, turn, name):
    W, I, V = body(turn=turn, size=size)
    row = measure(0.0, True, W, V, I, 1.0)
    from src.form_rules.measures import COL as M
    assert view_name(row[M["view"]]) == name


# ---------------------------------------------------------------- form rules
def test_rules_file_covers_all_exercises_and_is_well_formed():
    rules = _load_rules()["exercise"]
    assert sorted(rules) == ALL == sorted(MAIN) == sorted(config()["exercises"])
    for checks in rules.values():
        assert len(checks) >= 2
        for c in checks.values():
            assert c["measure"] in MEASURES and c["role"] in ("range", "form") and c["cue"] and c["joints"]
            assert set(c["views"]) <= {"front", "diagonal", "side"} and c.get("status") in (None, "trial", "logged")
            assert "low" in c or (c["fails"] in ("above", "below") and math.isfinite(c["limit"]))


@pytest.mark.parametrize("exercise", ALL)
def test_every_check_can_pass_and_fail(exercise, monkeypatch):
    """Each check is fed a value on either side of its limit, in a view it supports."""
    rules = _load_rules()["exercise"][exercise]
    turn = {"front": 0, "diagonal": 45, "side": 85}
    for k, c in rules.items():
        view = c["views"][0]
        lim = c.get("limit_front", c["limit"]) if "low" not in c and view == "front" else c.get("limit", c.get("high"))
        m = c.get("margin", 0) + 0.01
        good, bad = (lim - 0.01, lim + m) if c.get("fails", "above") == "above" else (lim + 0.01, lim - m)
        rows = []
        for i in range(30):
            W, I, V = body(elbow=170 - 100 * wave(i / 15), upper=10 + 80 * wave(i / 15), knee=175 - 90 * wave(i / 15),
                           lean=5 + 50 * wave(i / 15), turn=turn[view])
            W[MP["left_elbow"], 0] += 0.2 * wave(i / 15)                         # so that the angle between the arms moves
            W[MP["right_elbow"], 0] -= 0.2 * wave(i / 15)
            rows.append(frame_row(i / 15, True, W, V, I, 1.0))
        for value, status in ((good, "pass"), (bad, "fail")):
            monkeypatch.setitem(MEASURES, c["measure"], lambda r, v=value: v)
            g = grade(exercise, np.array(rows), "left", COL, {k: c})
            assert g["checks"][k]["status"] == status, (k, g)
            if status == "fail":
                logged = c.get("status") == "logged"
                assert g["failed"] == ([] if logged else [k])
                assert g["type"] == ("valid_full" if logged else "partial" if c["role"] == "range" else "form_failed")
                assert cue_of(g, {k: c}) is None if logged else cue_of(g, {k: c})["text"] == c["cue"]


def test_only_the_most_important_cue_is_given():
    rules = _load_rules()["exercise"]["barbell_biceps_curl"]
    assert cue_of({"failed": ["BC3", "BC1"]}, rules)["id"] == "BC1" and cue_of({"failed": []}, rules) is None


def test_strict_switch_silences_checks_tested_on_few_people(monkeypatch):
    assert _load_rules()["exercise"]["squat"]["SQ1"]["status"] == "trial"
    monkeypatch.setenv("COACH_FORM_STRICT", "1")
    assert _load_rules()["exercise"]["squat"]["SQ1"]["status"] == "logged"
    assert "status" not in _load_rules()["exercise"]["barbell_biceps_curl"]["BC1"]


def test_live_engine_and_set_report_agree():
    frames, s = [], CurlSet()
    for i in range(31):
        W, I, V = curl(i / 15)
        frames.append({"t": i / 15, "present": True, "world": W, "img": I, "vis": V, "aspect": 1.0})
        s.add_frame(i / 15, True, W, V, I, 1.0)
    s.set_reps([(0.0, None, 2.0)])
    live = FormRuleEngine().evaluate_rep("barbell_biceps_curl", frames, 0.0, None, 2.0)
    assert live == [(k, c["status"], c["value"]) for k, c in s.records[0]["checks"].items()]
    assert s.records[0]["type"] == "valid_full" and len(s.rows[0]) == len(COLS)


# ---------------------------------------------------------------- session: cue timing and changing exercise
def _session():
    from demo_app.backend.session import Session
    s = object.__new__(Session)
    s.mode, s.locked, s.other, s.told, s.cycle_seen, s.cue_t, s.curl = "auto", "squat", (None, 0), {}, 0, {}, CurlSet()
    return s


def test_a_set_opened_with_the_wrong_label_is_corrected():
    s = _session()
    sure = {"stable": True, "label": "deadlift"}
    for _ in range(3):
        s.switch(sure)
    assert s.locked == "squat"
    s.switch({"stable": False, "label": "deadlift"})                           # interrupted: starts again
    for _ in range(4):
        s.switch(sure)
    assert s.locked == "deadlift"


def test_the_same_cue_within_five_seconds_is_shown_and_marked_as_a_repeat():
    s = _session()
    s.curl.records = [{"idx": i, "end": 2.0 * i, "failed": ["SQ1"]} for i in (1, 2, 3, 4)]
    s.curl.exercise = "squat"
    assert s.next_cue(2.1) is None                                             # the rep's end may still move
    got = [s.next_cue(t) for t in (2.5, 2.6, 4.5, 6.5, 8.5)]
    assert [g and (g["id"], g["rep_idx"], g["repeat"]) for g in got] == [
        ("SQ1", 1, False), None, ("SQ1", 2, True), ("SQ1", 3, True), ("SQ1", 4, True)]


# ---------------------------------------------------------------- first live test, 2026-12-18
@pytest.mark.parametrize("fps", [5, 7, 14, 30])
def test_half_curls_are_graded_partial_and_full_ones_are_not_at_any_frame_rate(fps):
    for pose, kind in ((curl, "valid_full"), (lambda t: body(elbow=165 - 60 * wave(t)), "partial")):
        c, s = CycleCounter("barbell_biceps_curl"), CurlSet()
        for i in range(int(8.1 * fps)):
            W, I, V = pose(i / fps)
            c.add(s.add_frame(i / fps, True, W, V, I, 1.0))
        s.set_reps([(r.start, r.peak, r.end) for r in c.reps])
        assert [r["type"] for r in s.records] == [kind] * 4, (fps, s.records)


def test_half_reps_do_not_raise_the_count(monkeypatch):
    from types import SimpleNamespace
    from demo_app.backend.session import Session
    monkeypatch.setenv("COACH_FORM", "1")
    s = _session()
    s.locked, s.cycles_on, s.detection = "barbell_biceps_curl", True, SimpleNamespace(open_t=1.0)
    c = CycleCounter("barbell_biceps_curl")
    s.cycles = {"barbell_biceps_curl": c}
    for i in range(int(12.1 * 15)):                                            # 3 full curls, then 3 half ones
        t = i / 15
        W, I, V = curl(t) if t < 6 else body(elbow=165 - 60 * wave(t))
        c.add(s.curl.add_frame(t, True, W, V, I, 1.0))
    assert c.count == 6 and s.count() == 3 and s.curl.counts()["partial"] == 3
    assert s.reps_state(final=True)["count"] == 3
    cue = s.next_cue(20.0)
    assert cue is not None and cue["id"] == "BC3" and cue["text"] == "Curl all the way up"
    assert Session.count.__doc__


def test_the_page_is_never_served_from_an_old_copy():
    from demo_app.backend import app as A
    r = A.page("index.html")
    html = r.body.decode()
    assert r.headers["cache-control"] == "no-store"
    assert "/static/app.js?v=" in html and "/static/styles.css?v=" in html and '/static/app.js"' not in html


def test_stop_does_not_wait_for_a_long_queue():
    import asyncio
    import time
    from demo_app.backend.app import finish_tasks

    async def go():
        tasks = {asyncio.create_task(asyncio.sleep(30)), asyncio.create_task(asyncio.sleep(0))}
        t0 = time.monotonic()
        await finish_tasks(tasks, timeout=0.2)
        return time.monotonic() - t0
    assert asyncio.run(go()) < 2


def test_a_slightly_short_rep_counts_with_a_cue_and_a_half_rep_does_not():
    rules = _load_rules()["exercise"]["barbell_biceps_curl"]
    top = {}
    for swing in (110, 80, 60):
        rows = [frame_row(i / 30, True, *(lambda p: (p[0], p[2], p[1]))(body(elbow=170 - swing * wave(i / 30))), 1.0) for i in range(61)]
        g = grade("barbell_biceps_curl", np.array(rows), "left", COL, rules)
        top[swing] = (g["type"], g["failed"])
    assert top == {110: ("valid_full", []), 80: ("form_failed", ["BC3"]), 60: ("partial", ["BC3"])}


def test_the_run_log_is_written_without_the_r3b_counter():
    from types import SimpleNamespace
    from demo_app.backend import run_log
    s = SimpleNamespace(mode="auto", target=None, source="webcam", threshold=0.7, rec=SimpleNamespace(model_version="x", device="cpu"),
                        log_frames=[(0.0, 0, False), (0.1, 1, True)], log_preds=[], cycles_on=True, cycle=lambda: None)
    summ = {"exercise": None, "seconds": 1.0, "detection": {}, "reps": 1, "reps_new": {"count": 1, "final": True}, "curl": None}
    doc = run_log.build(s, summ, None)
    assert doc["count"] == 1 and doc["reps"]["r3b"] is None


# ---------------------------------------------------------------- second live test: arms not brought all the way down
def _curls(lows, fps=15, straight=173.0, top=62.0):
    """Curls whose returns end at the given elbow angles. -> CurlSet graded as in a live session"""
    c, s = CycleCounter("barbell_biceps_curl"), CurlSet()
    points = [(0.0, straight), (1.0, straight)]
    for low in lows:
        t = points[-1][0]
        points += [(t + 0.8, top), (t + 1.7, low), (t + 1.9, low)]
    T, A = zip(*points)
    for i in range(int(T[-1] * fps) + 1):
        W, I, V = body(elbow=float(np.interp(i / fps, T, A)))
        c.add(s.add_frame(i / fps, True, W, V, I, 1.0))
    s.arm = c.arm
    s.set_reps([(r.start, r.peak, r.end, c.returned(r)) for r in c.reps])
    return s


@pytest.mark.parametrize("fps", [8, 15, 30])
def test_each_lowering_is_judged_against_the_persons_own_straight_arm(fps):
    s = _curls([172, 170, 152, 173, 140, 171], fps)
    assert [r["type"] for r in s.records] == ["valid_full", "valid_full", "form_failed", "valid_full", "partial", "valid_full"]
    for i in (2, 4):
        c = s.records[i]["checks"]["BC4"]
        assert s.records[i]["failed"] == ["BC4"] and abs(c["own"] - 173) <= 3 and c["value"] < c["threshold"]


def test_an_arm_that_never_gets_quite_straight_for_the_camera_is_not_flagged():
    s = _curls([150, 148, 151, 149], straight=152.0)                           # MediaPipe reads some straight arms as 150
    assert [r["type"] for r in s.records] == ["valid_full"] * 4


def test_a_half_lowered_arm_between_two_curls_is_a_rep_of_its_own():
    s = _curls([172, 119, 172])                                                # was merged with the next curl into one long rep
    assert [r["type"] for r in s.records] == ["valid_full", "partial", "valid_full"]


def test_half_lateral_raises_are_not_counted():
    rules = _load_rules()["exercise"]["lateral_raise"]
    for height, kind in ((-0.02, "valid_full"), (-0.25, "form_failed"), (-0.42, "partial")):
        rows = np.full((31, len(COL) + len(COLS)), np.nan)
        for i in range(31):
            up = wave(i / 15)
            rows[i, 0] = i / 15
            for n, v in (("view", 5.0), ("upper_l", 10 + 80 * up), ("upper_r", 10 + 80 * up), ("hand_h", -1 + (1 + height) * up), ("lean", 3.0)):
                rows[i, COL[n]] = v
        g = grade("lateral_raise", rows, "left", COL, rules)
        assert g["type"] == kind and g["failed"] == ([] if kind == "valid_full" else ["LR4"])
