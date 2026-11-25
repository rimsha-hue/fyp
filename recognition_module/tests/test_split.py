"""Stage 1 splitter tests on a synthetic subjects table (no real data)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.research.split import (SplitConfig, TestSetGuard, ValidityRule, apply_validity,
                                build_groups, make_split, save_split)

CLASSES = [f"c{i}" for i in range(6)]


@pytest.fixture
def manifest():
    rng = np.random.default_rng(42)
    rows = []
    for s in range(40):
        for c in rng.choice(CLASSES, size=2, replace=False):
            for k in range(rng.integers(1, 4)):
                rows.append({"class": c, "subject_id": f"S{s:02d}"})
    rows += [{"class": "rare", "subject_id": "S00"}, {"class": "rare", "subject_id": "S01"}]
    df = pd.DataFrame(rows)
    df["name"] = [f"{c}/clip_{i}" for i, c in enumerate(df["class"])]
    df["frames"] = rng.integers(40, 400, len(df))
    df["no_pose_pct"] = rng.uniform(0, 30, len(df)).round(2)
    df["no_pose"] = (df.frames * df.no_pose_pct / 100).astype(int)
    df["multi_person"] = 0
    df["flags"] = ""
    df["skeleton_sha256"] = [f"h{i}" for i in range(len(df))]
    df["video_sha256"] = ""
    # invalid clips
    df.loc[3, "no_pose_pct"] = 91.0
    df.loc[5, "flags"] = "unreadable;no_skeleton"
    df.loc[7, "frames"] = 5
    df.loc[9, "subject_id"] = ""
    # an exact duplicate uploaded under two different subject ids
    df.loc[11, "skeleton_sha256"] = df.loc[12, "skeleton_sha256"] = "dup"
    df.loc[12, "subject_id"] = "S39" if df.loc[11, "subject_id"] != "S39" else "S38"
    return df


def run(manifest, **kw):
    return make_split(manifest, ValidityRule(**kw), SplitConfig(seed=0))


def subjects_of(manifest, names):
    m = manifest.set_index("name")
    return {m.loc[n, "subject_id"] for n in names if m.loc[n, "subject_id"]}


def test_validity_rule_applied_before_split_and_logged(manifest):
    split = run(manifest)
    excluded = {e["name"]: e["reasons"] for e in split["excluded"]}
    n = manifest.name
    assert "missing>70%" in excluded[n[3]]
    assert "flag:unreadable" in excluded[n[5]]
    assert "frames<16" in excluded[n[7]]
    assert "no_subject_id" in excluded[n[9]]
    assigned = set(split["test"]) | set(split["folds"][0]["train"]) | set(split["folds"][0]["val"])
    assert not assigned & set(excluded)
    assert len(assigned) + len(excluded) == len(manifest)


def test_subjects_disjoint_everywhere(manifest):
    split = run(manifest)
    test_s = subjects_of(manifest, split["test"])
    for f in split["folds"]:
        tr, va = subjects_of(manifest, f["train"]), subjects_of(manifest, f["val"])
        assert test_s.isdisjoint(tr | va)
        assert tr.isdisjoint(va)


def test_folds_partition_dev_and_val_covers_dev_once(manifest):
    split = run(manifest)
    dev = set().union(*(set(f["train"]) | set(f["val"]) for f in split["folds"]))
    assert dev.isdisjoint(split["test"])
    vals = [n for f in split["folds"] for n in f["val"]]
    assert sorted(vals) == sorted(dev)          # each dev clip validates exactly once


def test_duplicates_kept_together(manifest):
    split = run(manifest)
    a, b = manifest.name[11], manifest.name[12]
    assert any({a, b} <= set(d) for d in split["duplicate_sets"])
    assert (a in split["test"]) == (b in split["test"])
    for f in split["folds"]:
        assert (a in f["val"]) == (b in f["val"])


def test_rare_class_flagged(manifest):
    split = run(manifest)
    assert any(f.startswith("class rare: only 2 known subjects") for f in split["flags"])


def test_unknown_subject_own_group_is_flagged(manifest):
    split = run(manifest, unknown_subject="own_group")
    assert manifest.name[9] not in {e["name"] for e in split["excluded"]}
    assert any("without subject_id" in f for f in split["flags"])


def test_deterministic(manifest):
    a, b = run(manifest), run(manifest)
    assert a["test"] == b["test"] and a["folds"] == b["folds"]


def test_stats_report_missed_and_multi_person(manifest):
    s = run(manifest)["stats"]
    for part in [s["test"], s["dev"], s["folds"][0]["train"], s["folds"][0]["val"]]:
        assert {"missed_frame_pct", "multi_person_frame_pct", "subjects"} <= set(part)


def test_groups_merge_duplicates(manifest):
    kept, _ = apply_validity(manifest, ValidityRule())
    g, dups = build_groups(kept)
    i, j = (kept.index[kept.name == manifest.name[k]][0] for k in (11, 12))
    assert g[i] == g[j] and dups


def test_test_set_fixed_and_guarded(manifest, tmp_path):
    p = tmp_path / "split.json"
    save_split(run(manifest), p)
    with pytest.raises(RuntimeError):            # a different test set is refused
        other = make_split(manifest, ValidityRule(), SplitConfig(seed=1))
        if other["test"] == json.loads(p.read_text())["test"]:
            pytest.skip("seed 1 gave the same test set")
        save_split(other, p)
    guard = TestSetGuard(p)
    names = guard.open("run-1", "final evaluation")
    assert names == json.loads(p.read_text())["test"]
    with pytest.raises(PermissionError):         # second evaluation refused
        guard.open("run-2", "peek")
    guard.open("run-3", "erratum", reauthorise_reason="bug fix in metric code")
    assert len(guard.accesses()) == 2


def test_min_ids_per_class_constraints(manifest):
    from src.research.split import SplitConstraintError
    m = manifest[manifest["class"] != "rare"].reset_index(drop=True)
    cfg = SplitConfig(seed=0, n_folds=3, min_ids_per_class_test=2,
                      min_ids_per_class_val=2, max_seed_tries=20)
    split = make_split(m, ValidityRule(), cfg)
    k = m.set_index("name")
    for names in [split["test"]] + [f["val"] for f in split["folds"]]:
        d = k.loc[names]
        assert d.groupby("class")["subject_id"].nunique().min() >= 2
        assert set(d["class"]) == set(CLASSES)
    assert split["seeds_used"]["test"] is not None
    # impossible: the 'rare' class has only 2 subjects in all
    with pytest.raises(SplitConstraintError):
        make_split(manifest, ValidityRule(), SplitConfig(min_ids_per_class_test=3,
                                                         max_seed_tries=3))


def test_select_extra_train_only_train_and_not_val_person():
    from src.research.split import select_extra_train
    split = {"test": ["a/t1"], "folds": [{"train": ["a/d1"], "val": ["a/d2"]},
                                          {"train": ["a/d2"], "val": ["a/d1"]}]}
    subj = {"a/t1": "T", "a/d1": "D1", "a/d2": "D2"}
    ex = pd.DataFrame({"name": ["a/new1", "a/new2", "a/new3"],
                       "subject_id": ["N001", "D2", "D1"]})
    kept, dropped = select_extra_train(ex, split, 0, subj)
    assert kept == ["a/new1", "a/new3"] and dropped == ["a/new2"]   # D2 is in fold-0 val
    kept, dropped = select_extra_train(ex, split, 1, subj)
    assert kept == ["a/new1", "a/new2"] and dropped == ["a/new3"]
    with pytest.raises(ValueError):                                   # test person
        select_extra_train(pd.DataFrame({"name": ["a/x"], "subject_id": ["T"]}), split, 0, subj)
    with pytest.raises(ValueError):                                   # name collision
        select_extra_train(pd.DataFrame({"name": ["a/d2"], "subject_id": ["N9"]}), split, 0, subj)
