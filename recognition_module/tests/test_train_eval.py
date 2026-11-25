"""Class list from the split, missing val classes, clip-level logit averaging and
macro-F1 over the classes present (synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from src.research.metrics import aggregate_clips, summarise
from src.research.split import classes_from_split, classes_missing


@pytest.fixture
def manifest():
    rows = [("a/1", "a"), ("a/2", "a"), ("b/1", "b"), ("b/2", "b"), ("c/1", "c"),
            ("other/1", "other"), ("other/2", "other")]      # class outside the split
    return pd.DataFrame(rows, columns=["name", "class"])


@pytest.fixture
def split():
    return {"test": ["c/1"],
            "folds": [{"train": ["a/1", "b/1"], "val": ["a/2", "b/2"]},
                      {"train": ["a/2", "b/2"], "val": ["a/1"]}]}


def test_classes_come_from_split_not_manifest(manifest, split):
    # 'other' is in the manifest only; 'c' is test-only, and the test list is not read
    assert classes_from_split(manifest, split) == ["a", "b"]


def test_missing_val_classes(manifest, split):
    classes = classes_from_split(manifest, split)
    assert classes_missing(manifest, split["folds"][0]["val"], classes) == []
    assert classes_missing(manifest, split["folds"][1]["val"], classes) == ["b"]


def test_clip_score_is_mean_of_window_logits():
    logits = np.array([[2.0, 0.0], [0.0, 1.0], [5.0, 1.0], [0.0, 0.0]])
    clip = np.array([0, 0, 1, 1])
    ids, s = aggregate_clips(logits, clip)
    assert ids.tolist() == [0, 1]
    np.testing.assert_allclose(s, [[1.0, 0.5], [2.5, 0.5]])
    # averaging logits can differ from averaging softmax probabilities
    logits = np.array([[10.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    clip = np.zeros(3, int)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert aggregate_clips(logits, clip)[1].argmax() == 0
    assert aggregate_clips(p, clip)[1].argmax() == 1


def test_macro_f1_over_present_classes():
    y_true = np.array([0, 0, 1, 1])          # class 2 absent from this set
    y_pred = np.array([0, 0, 1, 1])
    all_ = summarise(y_true, y_pred, 3, n_boot=10)
    pres = summarise(y_true, y_pred, 3, n_boot=10, macro_over="present")
    assert all_["macro_f1"] == pytest.approx(2 / 3)   # old behaviour: absent class = 0
    assert pres["macro_f1"] == pytest.approx(1.0)
    assert pres["classes_absent"] == [2]
    assert pres["per_class"][2]["note"] == "absent from set"
    with pytest.raises(ValueError):
        summarise(y_true, y_pred, 3, n_boot=10, macro_over="bad")


def test_no_window_clip_still_counts_as_error():
    y_true = np.array([0, 1, 1])
    y_pred = np.array([0, 1, -1])            # -1 = clip without windows
    m = summarise(y_true, y_pred, 2, n_boot=10, macro_over="present")
    assert m["top1"] == pytest.approx(2 / 3)
    assert m["macro_f1"] < 1.0
