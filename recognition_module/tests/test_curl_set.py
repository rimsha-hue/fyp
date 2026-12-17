import copy
import math

import pytest

from src.form_rules import curl
from src.form_rules.curl import CurlSet, NAN
from demo_app.backend import curl_report


@pytest.fixture(autouse=True)
def first_limits(monkeypatch):
    """These tests are about the grading logic and were written for the first limits (before Stage 18 moved them)."""
    doc = copy.deepcopy(curl._load_rules())
    old = {"SQ3": 37.2583353680898, "SQ4": 0.35, "PU1": 150.0, "PU3": 70.0, "BC1": 45.0, "BC2": 15.0, "BC3": 131.12981556604,
           "BC4": 140.0}
    for checks in doc["exercise"].values():
        for k, c in checks.items():
            c.pop("status", None)
            c.pop("margin", None)
            c["limit"] = old.get(k, c.get("limit"))
    doc["exercise"]["barbell_biceps_curl"]["BC2"]["limit_front"] = 22.1
    monkeypatch.setattr(curl, "_load_rules", lambda: doc)


def build(span=0.02, reps=((0, 2), (2, 4), (4, 6), (6, 8)), top=(40, 40, 140, 40), swing=(2, 2, 2, 2), drift=(10, 10, 10, 50),
          lean_nan=False):
    """One row per 0.1 s; elbow goes 160 -> top -> 160 inside each rep."""
    cs = CurlSet()
    for i, (s, e) in enumerate(reps):
        for k in range(21):
            t = s + k * (e - s) / 20
            elbow = 160 - (160 - top[i]) * math.sin(math.pi * k / 20)
            lean = NAN if lean_nan else 5 + swing[i] * (k / 20)
            cs.rows.append((t, elbow, elbow, drift[i], drift[i], lean, 0.0, 0.5, span))
    return cs


def test_types_side_and_front_oblique():
    for span in (0.02, 0.10, 0.30):                       # side, diagonal, front -> side / front-oblique
        cs = build(span=span, top=(40, 40, 140, 40), swing=(2, 30, 2, 2), drift=(10, 10, 10, 10))
        cs.set_reps([(0, None, 2), (2, None, 4), (4, None, 6)])
        t = [r["type"] for r in cs.records]
        assert t == ["valid_full", "form_failed", "partial"]
        assert cs.records[0]["view"] == ("side" if span < 0.04 else "front_oblique")
        assert cs.counts()["valid_full"] == 1


def test_simultaneous_failures_and_partial_keeps_form():
    cs = build(top=(40, 40, 140, 40), swing=(30, 2, 30, 2), drift=(50, 10, 50, 10))
    cs.set_reps([(0, None, 2), (4, None, 6)])
    r0, r1 = cs.records
    assert r0["type"] == "form_failed" and set(r0["failed"]) == {"BC1", "BC2"}
    assert r1["type"] == "partial" and r1["checks"]["BC1"]["status"] == "fail"      # form kept on a partial
    assert "BC3" in r1["failed"] and "BC4" not in r1["failed"]


def test_not_assessable_and_unverified():
    cs = build(lean_nan=True)
    cs.set_reps([(0, None, 2)])
    r = cs.records[0]
    assert r["checks"]["BC2"]["status"] == "not_assessable" and r["checks"]["BC2"]["value"] is None
    assert r["type"] == "valid_full"                                                # only assessable checks count
    cs.set_reps([(50, None, 52)])                                                   # no frames there
    assert cs.records[0]["type"] == "unverified"
    cs2 = build(span=NAN)
    cs2.set_reps([(0, None, 2)])
    assert cs2.records[0]["type"] == "unverified"                                   # view not assessable


def test_recount_is_idempotent_and_fallback_unverified():
    cs = build()
    reps = [(0, None, 2), (2, None, 4)]
    assert cs.set_reps(reps)
    assert not cs.set_reps(reps)                                                    # same list: nothing changes
    cs.set_reps([(0, None, 2), (2, None, 4), (4, None, 6)])
    cs.set_reps([(0, None, 2), (2, None, 4)])                                       # replacement shrinks it again
    assert len(cs.records) == 2 and sum(cs.counts().values()) == 2
    cs.set_reps(reps, final_count=5)                                                # fallback adds 3 unverified
    assert cs.counts()["unverified"] == 3 and cs.counts()["valid_full"] == 2
    cs.set_reps([], final_count=4)                                                  # fallback only
    assert cs.counts() == {"valid_full": 0, "form_failed": 0, "partial": 0, "unverified": 4}


def test_report_html_self_contained():
    cs = build()
    cs.set_reps([(0, None, 2), (2, None, 4), (4, None, 6), (6, None, 8)], final_count=5)
    html = curl_report.render(cs.snapshot())
    assert "<svg" in html and "Valid full" in html and "http" not in html.replace("http-equiv", "")
    assert "provisional" in html


def rows_for(ex, reps, low, extra, span=0.02):
    """Rows (16 columns) for squat / push-up reps: main angle 170 -> low -> 170. extra = (lean or ratio, body line)."""
    cs = CurlSet()
    cs.exercise = ex
    for i, (s, e) in enumerate(reps):
        for k in range(21):
            t = s + k * (e - s) / 20
            ang = 170 - (170 - low[i]) * math.sin(math.pi * k / 20)
            r = [t, ang, ang, NAN, NAN, extra[i][0], 0.0, 0.0, span, ang, ang, extra[i][1], extra[i][2], extra[i][2], 0.0, 0.5]
            cs.rows.append(tuple(r))
    return cs


def test_squat_types_and_views():
    reps = [(0, 2), (2, 4), (4, 6)]
    # (lean, ratio, body) per rep; depth: 80 ok, 80 ok but leaning, 120 too shallow
    cs = rows_for("squat", reps, low=(80, 80, 120), extra=((20, 1.0, 0), (50, 1.0, 0), (20, 1.0, 0)))
    cs.set_reps([(s, None, e) for s, e in reps])
    assert [r["type"] for r in cs.records] == ["valid_full", "form_failed", "partial"]
    assert cs.records[1]["failed"] == ["SQ3"] and cs.records[0]["checks"]["SQ2"]["status"] == "not_assessable"
    front = rows_for("squat", reps, low=(80, 80, 80), extra=((20, 0.9, 0), (20, 0.5, 0), (20, 0.5, 0)), span=0.3)
    front.set_reps([(s, None, e) for s, e in reps])
    assert [r["type"] for r in front.records] == ["valid_full", "form_failed", "form_failed"]
    assert front.records[1]["checks"]["SQ3"]["status"] == "not_assessable"            # lean is a side-view check


def test_pushup_types():
    reps = [(0, 2), (2, 4), (4, 6)]
    cs = rows_for("push_up", reps, low=(80, 80, 130), extra=((0, 0, 170), (0, 0, 140), (0, 0, 170)))
    cs.set_reps([(s, None, e) for s, e in reps])
    assert [r["type"] for r in cs.records] == ["valid_full", "form_failed", "partial"]
    assert cs.records[1]["failed"] == ["PU1"]
    cs.set_reps([(s, None, e) for s, e in reps], final_count=5)
    assert cs.counts()["unverified"] == 2 and cs.snapshot()["info"]["title"] == "Push-up"
    assert "Push-up" in curl_report.render(cs.snapshot())


def test_squat_knee_past_toe_and_stance_and_pushup_flare():
    reps = [(0, 2), (2, 4)]
    cs = rows_for("squat", reps, low=(80, 80), extra=((20, 1.0, 0), (20, 1.0, 0)), span=0.1)    # diagonal
    for i, r in enumerate(cs.rows):
        row = list(r) + [NAN] * (21 - len(r))
        row[16] = row[17] = 0.0 if r[0] < 2 else 0.5          # rep 2: knee well past the toe
        row[18] = 1.5 if r[0] < 2 else 3.2                    # rep 2: feet too wide
        cs.rows[i] = tuple(row)
    cs.set_reps([(s, None, e) for s, e in reps])
    a, b = cs.records
    assert a["type"] == "valid_full" and a["checks"]["SQ4"]["status"] == "pass" and a["checks"]["SQ5"]["status"] == "pass"
    assert b["type"] == "form_failed" and set(b["failed"]) == {"SQ4", "SQ5"}
    pu = rows_for("push_up", reps, low=(80, 80), extra=((0, 0, 170), (0, 0, 170)))
    for i, r in enumerate(pu.rows):
        row = list(r) + [NAN] * (21 - len(r))
        row[19] = row[20] = 45.0 if r[0] < 2 else 90.0
        pu.rows[i] = tuple(row)
    pu.set_reps([(s, None, e) for s, e in reps])
    assert [r["type"] for r in pu.records] == ["valid_full", "form_failed"] and pu.records[1]["failed"] == ["PU3"]


def test_curl_front_view_swing_and_split_range_checks():
    # front view (span .3): swing seen as torso foreshortening; world lean is flat so only the new measure can see it
    cs = build(span=0.3, top=(40, 40, 140, 40), swing=(0, 0, 0, 0), drift=(10, 10, 10, 10))
    for i, r in enumerate(cs.rows):
        row = list(r) + [NAN] * (22 - len(r))
        row[21] = 2.0 if r[0] < 2 else 2.0 * (1 - 0.15 * abs(math.sin(r[0] * 3)))    # rep 2: torso shortens ~15 %
        cs.rows[i] = tuple(row)
    cs.set_reps([(0, None, 2), (2, None, 4)])
    a, b = cs.records
    assert a["checks"]["BC2"]["status"] == "pass" and b["checks"]["BC2"]["status"] == "fail" and b["failed"] == ["BC2"]
    # not curling to the top and not lowering enough are separate checks
    lo = build(top=(40, 40, 140, 40))
    lo.set_reps([(4, None, 6)])
    assert lo.records[0]["failed"] == ["BC3"]
    hi = build(top=(40, 40, 40, 40))
    for i, r in enumerate(hi.rows):
        hi.rows[i] = (r[0],) + tuple(min(x, 120) if k < 2 else x for k, x in enumerate(r[1:3])) + r[3:]   # never extends past 120
    hi.set_reps([(0, None, 2)])
    assert hi.records[0]["failed"] == ["BC4"]


def _spike(cs, col, value, every=None, at=None):
    for i, r in enumerate(cs.rows):
        row = list(r) + [NAN] * (22 - len(r))
        if (at is not None and i == at) or (every and i % every == 0):
            row[col] = value
        cs.rows[i] = tuple(row)


def test_bc1_judged_on_percentile_not_single_frame():
    cs = build(drift=(10, 10, 10, 10))
    _spike(cs, 3, 90.0, at=5)
    _spike(cs, 4, 90.0, at=5)
    cs.set_reps([(0, None, 2)])
    assert cs.records[0]["checks"]["BC1"]["status"] == "pass"          # one jittery frame
    cs2 = build(drift=(10, 10, 10, 10))
    _spike(cs2, 3, 60.0, every=2)
    _spike(cs2, 4, 60.0, every=2)
    cs2.set_reps([(0, None, 2)])
    assert cs2.records[0]["checks"]["BC1"]["status"] == "fail"         # sustained drift


def test_pu1_judged_on_percentile_not_single_frame():
    reps = [(0, 2)]
    cs = rows_for("push_up", reps, low=(80,), extra=((0, 0, 170),))
    _spike(cs, 12, 100.0, at=5)
    _spike(cs, 13, 100.0, at=5)
    cs.set_reps([(0, None, 2)])
    assert cs.records[0]["checks"]["PU1"]["status"] == "pass"
    cs2 = rows_for("push_up", reps, low=(80,), extra=((0, 0, 170),))
    _spike(cs2, 12, 140.0, every=2)
    _spike(cs2, 13, 140.0, every=2)
    cs2.set_reps([(0, None, 2)])
    assert cs2.records[0]["checks"]["PU1"]["status"] == "fail"


def test_reps_before_set_open_are_not_counted(monkeypatch):
    from types import SimpleNamespace
    from demo_app.backend.session import Session
    monkeypatch.setenv("COACH_FORM", "1")
    s = object.__new__(Session)
    s.mode, s.target, s.locked, s.set_id, s.go_t = "target", "barbell_biceps_curl", None, 1, 0.0
    s.curl, s.curl_old, s.curl_sent = build(), [], None
    s.detection = SimpleNamespace(open_t=3.0)
    reps = [(0, None, 2), (2, None, 4), (4, None, 6)]
    m = s.curl_message(reps, final_count=5, force=True)               # 3 graded + 2 fallback; rep 1 ended before open
    assert len(m["reps"]) == 2 and m["reps"][0]["start"] == 2
    assert m["counts"]["unverified"] == 2                              # 5 - 1 excluded - 2 graded
    s.detection = SimpleNamespace(open_t=None)
    assert len(s.curl_message(reps, final_count=3, force=True)["reps"]) == 3
