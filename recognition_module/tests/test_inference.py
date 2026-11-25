"""Recognition inference API (src/inference/recognize.py, docs/RECOGNITION_API.md). CPU, dev clips only.

  .venv\\Scripts\\python.exe -m pytest tests/test_inference.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from src.inference.recognize import (SetTracker, check_allowed, clip_option_d, frames_from_skeleton_folder,  # noqa: E402
                                     frames_to_arrays, load_recognizer, recognize_skeleton)
from src.live.contracts import RECOGNITION_STATUS, RecognitionEvent, SetEvent  # noqa: E402

CLASSES = ["barbell_biceps_curl", "chest_fly_machine", "deadlift", "lateral_raise", "leg_raises",
           "pull_up", "push_up", "squat", "tricep_dips", "tricep_pushdown"]
DEV_SKEL = REPO / "data/processed/skeletons_v2_dev_v3"
SPLIT = REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json"
MANIFEST = REPO / "results/stage_6_sgkf_split/manifest_dev_v3.csv"
# 3 dev clips (not test): 25 fps (resampled) and 29.97 fps, 58-114 frames
DEV_CLIPS = ["squat/squat_7", "barbell_biceps_curl/barbell biceps curl_1", "tricep_pushdown/tricep pushdown_1"]
W = 59 / 30                                       # window length t1 - t0


# ------------------------------------------------------------------------------- SetTracker (no model)
def ev(t, status="ok", raw="squat", voted=None, stable=False):
    if status not in ("ok", "uncertain"):
        return RecognitionEvent(t=t, window=(t - W, t), status=status)
    p = np.full(10, 0.01)
    p[CLASSES.index(raw)] = 0.91
    return RecognitionEvent(t=t, window=(t - W, t), status=status, raw_label=raw, probs=p,
                            voted_label=voted or raw, voted_conf=0.9, stable=stable)


def run(tr, events):
    out = []
    for e in events:
        out += [(e.t, s) for s in tr.update(e)]
    return out


def test_set_opens_on_stable_and_starts_at_first_window():
    tr = SetTracker(CLASSES)
    evs = [ev(2.0), ev(2.5), ev(3.0, stable=True)]
    out = run(tr, evs)
    assert len(out) == 1
    t, s = out[0]
    assert (s.kind, s.set_id, s.label, s.reason, t) == ("open", 1, "squat", "stable_label", 3.0)
    assert s.t_start == pytest.approx(2.0 - W, abs=1e-4)          # times are rounded to 4 decimals
    assert tr.current()["t_end"] is None


def test_start_at_most_6_s_back_and_after_idle():
    tr = SetTracker(CLASSES)
    evs = [ev(1.0, "not_moving")] + [ev(2.0 + 0.5 * k, "uncertain") for k in range(20)] + [ev(12.0, stable=True)]
    (t, s), = run(tr, evs)
    assert s.t_start >= 12.0 - 6.0 - 1e-9


def test_short_uncertain_gap_and_other_label_keep_set_open():
    tr = SetTracker(CLASSES)
    evs = [ev(2.0), ev(2.5), ev(3.0, stable=True)]
    evs += [ev(3.5 + 0.5 * k, "uncertain") for k in range(6)]               # 3 s uncertain
    evs += [ev(6.5, raw="deadlift", voted="squat"), ev(7.0), ev(7.5, stable=True)]
    out = run(tr, evs)
    assert [s.kind for _, s in out] == ["open"]
    assert tr.current()["set_id"] == 1 and tr.current()["t_end"] is None


def test_close_after_5_s_idle_not_before():
    tr = SetTracker(CLASSES)
    evs = [ev(2.0), ev(2.5), ev(3.0, stable=True), ev(3.5)]
    evs += [ev(4.0 + 0.5 * k, "not_moving" if k % 2 else "no_body") for k in range(10)]   # 4.0 .. 8.5
    out = run(tr, evs)
    assert [s.kind for _, s in out] == ["open"]                                        # 4.5 s idle: open
    out = run(tr, [ev(9.0, "no_body")])                                               # 5.0 s idle
    (t, s), = out
    assert (s.kind, s.reason, t) == ("close", "idle", 9.0)
    c = tr.closed[0]
    assert c["t_end"] == pytest.approx(3.5) and c["label"] == "squat" and c["n_predictions"] == 4
    assert tr.current() == c                                                          # just closed
    assert tr.update(ev(9.5, "no_body")) == [] and tr.current() is None


def test_active_prediction_resets_idle_timer():
    tr = SetTracker(CLASSES)
    run(tr, [ev(2.0), ev(2.5), ev(3.0, stable=True)])
    out = run(tr, [ev(3.5 + 0.5 * k, "not_moving") for k in range(8)] + [ev(7.5, "uncertain")]
              + [ev(8.0 + 0.5 * k, "not_moving") for k in range(9)])                 # 4 s, 1 active, 4 s
    assert out == []


def test_close_and_reopen_on_label_change():
    tr = SetTracker(CLASSES)
    evs = [ev(2.0), ev(2.5), ev(3.0, stable=True), ev(3.5)]
    evs += [ev(4.0, raw="deadlift", voted="squat"), ev(4.5, raw="deadlift", voted="deadlift"),
            ev(5.0, raw="deadlift", voted="deadlift", stable=True)]
    out = run(tr, evs)
    assert [(s.kind, s.reason, s.set_id) for _, s in out] == [
        ("open", "stable_label", 1), ("close", "label_change", 2 - 1), ("open", "stable_label", 2)]
    assert out[1][0] == out[2][0] == 5.0
    first, second = tr.closed[0], tr.current()
    assert first["label"] == "squat" and first["t_end"] == pytest.approx(3.5)
    assert second["label"] == "deadlift" and second["t_start"] >= first["t_end"]


def test_finish_closes_open_set():
    tr = SetTracker(CLASSES)
    run(tr, [ev(2.0), ev(2.5), ev(3.0, stable=True), ev(3.5, "uncertain", raw="deadlift")])
    (s,) = tr.finish(4.0)
    assert (s.kind, s.reason, s.t) == ("close", "end_of_input", 4.0)
    assert tr.closed[0]["t_end"] == pytest.approx(3.0)            # last squat window, not the deadlift one
    assert tr.finish(5.0) == []


# --------------------------------------------------------------------------------- input checks / guard
def test_frames_to_arrays_rejects_bad_input():
    good = {"t": 0.0, "present": True, "world": np.zeros((33, 3)).tolist(), "vis": [1.0] * 33}
    frames_to_arrays([good, {"t": 0.1, "present": False}])
    for bad in ([], [{"t": 0.0}], [{**good, "world": [[0, 0, 0]]}], [{**good, "vis": None}],
                [good, {**good, "t": -1.0}]):
        with pytest.raises(ValueError):
            frames_to_arrays(bad)


def test_guard_refuses_test_clip_and_fit3d():
    test_clip = json.loads(SPLIT.read_text(encoding="utf-8"))["test"][0]      # name only, nothing opened
    with pytest.raises(PermissionError):
        check_allowed(f"data/raw/videos/{test_clip}.mp4")
    with pytest.raises(PermissionError):
        check_allowed("workdir/research/s10_fit3d/s09/squat.mp4")
    check_allowed(f"data/raw/videos/{DEV_CLIPS[0]}.mp4")


# ------------------------------------------------------------------------------- with the model (CPU)
@pytest.fixture(scope="module")
def rec():
    if not all((REPO / "results/final_a2" / f).exists() for f in ("final_a2_s0_last.pt", "final_a2_s1_last.pt")):
        pytest.skip("final_a2 checkpoints not downloaded (python scripts/download_models.py)")
    return load_recognizer("cpu")


@pytest.fixture(scope="module")
def fps_of():
    if not DEV_SKEL.exists():
        pytest.skip(f"local dev skeletons not present ({DEV_SKEL.relative_to(REPO)}); data is not shipped")
    man =pd.read_csv(MANIFEST, dtype={"subject_id": str}).drop_duplicates("name").set_index("name")
    dev = {n for f in json.loads(SPLIT.read_text(encoding="utf-8"))["folds"] for n in f["val"]}
    assert set(DEV_CLIPS) <= dev
    return {n: float(man.loc[n, "effective_fps"]) for n in DEV_CLIPS}


def test_recognize_skeleton_output_matches_spec(rec, fps_of):
    n = DEV_CLIPS[1]
    frames = frames_from_skeleton_folder(DEV_SKEL / n, rec, fps_of[n])
    out = recognize_skeleton({"frames": frames, "fps": fps_of[n]}, rec)
    out = json.loads(json.dumps(out, allow_nan=False))                       # valid JSON, no NaN
    assert set(out) == {"model_version", "classes", "status", "input", "sets", "set_events", "events",
                        "clip_option_d"}
    assert out["model_version"] == "final_a2:4bd0704b:6aa30435" and out["classes"] == CLASSES
    assert out["status"] == "ok" and out["input"]["frames"] == len(frames)
    keys = {"type", "t", "window", "status", "raw_label", "probs", "voted_label", "voted_conf", "stable",
            "model_version", "top3", "set"}
    assert out["events"] and all(set(e) == keys for e in out["events"])
    for e in out["events"]:
        RecognitionEvent.from_json({k: v for k, v in e.items() if k not in ("top3", "set")})
        assert e["status"] in RECOGNITION_STATUS
        assert e["window"][1] == e["t"] and e["window"][0] == pytest.approx(e["t"] - W, abs=1e-4)
        if e["status"] in ("ok", "uncertain"):
            assert len(e["probs"]) == 10 and abs(sum(e["probs"]) - 1) < 1e-3 and len(e["top3"]) == 3
            assert e["status"] == ("ok" if e["voted_conf"] >= 0.7 else "uncertain")
    ts = [e["t"] for e in out["events"]]
    assert all(b - a >= 0.5 - 1e-9 for a, b in zip(ts, ts[1:]))
    for s in out["set_events"]:
        SetEvent.from_json(s)
    for s in out["sets"]:
        assert set(s) == {"set_id", "label", "label_conf", "top3", "t_start", "t_end", "n_predictions"}
        assert s["t_start"] <= s["t_end"]
    d = out["clip_option_d"]
    assert set(d) == {"label", "probs", "logits", "n_windows"} and d["label"] == "barbell_biceps_curl"


def test_no_body_anywhere(rec):
    frames = [{"t": k / 30, "present": False} for k in range(120)]
    out = recognize_skeleton(frames, rec)
    assert out["status"] == "no_body" and out["sets"] == [] and out["set_events"] == []
    assert out["clip_option_d"] is None
    assert {e["status"] for e in out["events"]} <= {"warming", "no_body"}


def test_clip_option_d_matches_stage9_function(rec, fps_of, tmp_path):
    """clip_option_d == eval_test_final.option_d on window_clip_logits(stride 1) on the training cache."""
    import eval_test_final as E
    from src.research.dataset_v2 import load_or_build
    names = DEV_CLIPS
    rc = E.run_config("efficientgcn", 0)
    clips = load_or_build(names, fps_of, E.window_dcfg(rc, str(DEV_SKEL.relative_to(REPO))), REPO,
                          tmp_path / "cache", log=lambda *x: None)
    labels_of = {n: 0 for n in names}
    r = {}
    for s in (0, 1):
        net, _, g = E.window_net("efficientgcn", s, torch.device("cpu"))
        r[s] = E.window_clip_logits(net, g.layout, clips, names, labels_of, E.DENSE, torch.device("cpu"))
    _, Ld = E.option_d({s: r[s]["plain"] for s in (0, 1)}, {s: r[s]["mirror"] for s in (0, 1)})
    for i, n in enumerate(names):
        frames = frames_from_skeleton_folder(DEV_SKEL / n, rec, fps_of[n])
        ts, present, world, _ = frames_to_arrays(frames)
        mine = clip_option_d(rec, world, present, fps_of[n])
        diff = float(np.abs(mine["_logits_full"] - Ld[i]).max())
        print(f"clip_option_d vs Stage 9 option_d: {n}: max abs logit diff {diff:.2e}, {mine['n_windows']} windows")
        assert diff < 1e-4, (n, diff)
        assert mine["label"] == n.split("/")[0]
