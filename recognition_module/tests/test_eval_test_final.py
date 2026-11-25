"""Stage 9 test-evaluation script, CPU toy checks (never opens the real test set)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import eval_test_final as E  # noqa: E402


def test_option_d_matches_eval_tta_order():
    rng = np.random.default_rng(0)
    p = {s: rng.normal(size=(5, 4)) for s in (0, 1)}
    m = {s: rng.normal(size=(5, 4)) for s in (0, 1)}
    pred, L = E.option_d(p, m)
    ref = ((p[0] + m[0]) / 2 + (p[1] + m[1]) / 2) / 2                 # eval_tta.option_logits("d")
    assert np.allclose(L, ref) and (pred == ref.argmax(1)).all()
    a = E.option_a(p)
    assert all((a[s] == p[s].argmax(1)).all() for s in (0, 1))


def test_dev_sample_is_deterministic_and_per_class():
    man = pd.DataFrame({"name": [f"c{c}/x{i}" for c in range(3) for i in range(7)],
                        "class": [f"c{c}" for c in range(3) for _ in range(7)]})
    s = E.dev_sample(list(man["name"]), man, 2)
    assert s == ["c0/x0", "c0/x6", "c1/x0", "c1/x6", "c2/x0", "c2/x6"]
    assert E.dev_sample(list(man["name"]), man, 1) == ["c0/x0", "c1/x0", "c2/x0"]


def test_test_set_not_opened_when_dev_checks_fail(monkeypatch):
    opened = []
    monkeypatch.setattr(E.TestSetGuard, "open", lambda *a, **k: opened.append(1) or [])
    with pytest.raises(AssertionError, match="dev checks failed"):
        E.run_test(SimpleNamespace(approved_by="x", device="cpu"), {}, {"all_pass": False}, None, "t",
                   lambda *a: None)
    assert opened == []


def test_checkpoint_table_covers_all_arms_and_seeds():
    assert set(E.CKPT) == {(a, s) for a in E.ARMS for s in (0, 1)}
    assert all(len(h) == 64 for h in E.CKPT.values())


def test_same_array_handles_nan_and_non_numeric():
    a = np.array([1.0, np.nan])
    assert E.same_array(a, a.copy()) and not E.same_array(a, np.array([1.0, 2.0]))
    s = np.array(["x", "y"])
    assert E.same_array(s, s.copy()) and not E.same_array(s, np.array(["x", "z"]))
    assert not E.same_array(np.zeros(2, np.float32), np.zeros(2, np.float64))
