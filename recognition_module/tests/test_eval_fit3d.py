"""Stage 10 Fit3D evaluation: mapping, scoring and bootstrap helpers (CPU, toy data; no Fit3D files)."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import eval_fit3d as F  # noqa: E402
from src.research.vjepa2.data import num_frames  # noqa: E402


def test_mapping_is_the_planned_one():
    assert F.MAP == {"squat": "squat", "deadlift": "deadlift", "pushup": "push_up", "diamond_pushup": "push_up",
                     "side_lateral_raise": "lateral_raise", "dumbbell_biceps_curls": "barbell_biceps_curl"}
    classes = json.loads((REPO / "results/final_a2/run_config_s0.json").read_text(encoding="utf-8"))["classes"]
    assert set(F.MAPPED) <= set(classes) and len(F.MAPPED) == 5


def test_absent_class_prediction_is_an_error_for_macro_f1():
    t = np.array(["squat", "squat", "deadlift", "deadlift"])
    assert F.macro5(t, t) == 1.0 / 1.0 * (2 / 5)       # 2 of the 5 mapped classes present, both perfect
    p = np.array(["squat", "pull_up", "deadlift", "deadlift"])
    assert F.macro5(t, p) < F.macro5(t, t)


def test_cluster_bootstrap_keeps_whole_subjects():
    subj = np.array(["s1", "s1", "s2", "s2", "s2", "s3"])
    for idx in F.cluster_boot(subj, n=50):
        for s in set(subj[idx]):
            assert (subj[idx] == s).sum() % (subj == s).sum() == 0


def test_clip_without_window_is_no_prediction_and_an_error():
    L = np.array([[0.1, 0.9], [np.nan, np.nan], [2.0, -1.0]])
    assert list(F.to_pred(L, ["squat", "deadlift"])) == ["deadlift", F.NO_PRED, "squat"]
    t = np.array(["squat", "deadlift"])
    assert F.macro5(t, np.array(["squat", F.NO_PRED])) < F.macro5(t, t)
    import pandas as pd
    sub = pd.DataFrame({"label": t, "subject": ["s1", "s2"]})
    P = {("efficientgcn", "d"): [np.array(["squat", F.NO_PRED])]}
    r = F.score_set(P, sub, F.cluster_boot(sub.subject.values, n=5), F.clip_boot(2, n=5))[0]
    assert r["no_prediction_pct"] == 50.0 and r["absent_class_pct"] == 0.0 and r["acc"] == 0.5


def test_span_source_counts_its_own_frames():
    assert num_frames({"kind": "span", "path": "x.mp4", "first": 97, "last": 600}) == 504
