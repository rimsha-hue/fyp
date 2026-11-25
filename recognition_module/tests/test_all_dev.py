"""--all-dev (final model): trains on every dev clip of the split, no val fold, never a test clip."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train_research import all_dev_fold  # noqa: E402


def toy_split():
    folds = [{"train": ["b/1", "c/1", "c/2"], "val": ["a/1", "a/2"]},
             {"train": ["a/1", "a/2", "c/1", "c/2"], "val": ["b/1"]},
             {"train": ["a/1", "a/2", "b/1"], "val": ["c/1", "c/2"]}]
    return {"folds": folds, "test": ["a/9", "b/9"]}


def test_all_dev_is_every_dev_clip_and_no_val():
    f = all_dev_fold(toy_split())
    assert f["train"] == ["a/1", "a/2", "b/1", "c/1", "c/2"] and f["val"] == []


def test_all_dev_refuses_test_clip_or_uncovered_dev():
    s = toy_split()
    s["folds"][0]["train"].append("a/9")                  # a test clip leaked into dev
    with pytest.raises(AssertionError):
        all_dev_fold(s)
    s = toy_split()
    s["folds"][0]["train"].append("d/1")                  # dev clip in no val fold
    with pytest.raises(AssertionError):
        all_dev_fold(s)


def test_all_dev_on_the_a2_split_is_the_328_clips():
    s = json.loads((REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json")
                   .read_text(encoding="utf-8"))
    f = all_dev_fold(s)
    assert len(f["train"]) == 328 and not set(f["train"]) & set(s["test"])


def test_original_setup_all_dev_lists():
    """train_original_sgkf.py --all-dev: same 328 clips as train_research --all-dev, empty eval set."""
    from train_original_sgkf import fold_lists
    s = json.loads((REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json")
                   .read_text(encoding="utf-8"))
    tr, va = fold_lists(s, 0, all_dev=True)
    assert tr == all_dev_fold(s)["train"] and va == []
    assert fold_lists(s, 2) == (s["folds"][2]["train"], s["folds"][2]["val"])
