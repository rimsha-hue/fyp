"""Stage 1: subject-grouped, leakage-checked splits.

1. An explicit validity rule is applied BEFORE splitting; every excluded clip
   is listed with its reasons (no silent dropping).
2. Exact duplicate clips (same video or skeleton hash) are merged into one
   group, so duplicates can never sit on both sides of a split.
3. A fixed held-out TEST set is chosen by subject (one fold of a seeded
   StratifiedGroupKFold). It is meant to be evaluated once (TestSetGuard).
4. The remaining DEV set is split by StratifiedGroupKFold into k train/val
   folds; val is for checkpoint selection and tuning.
5. Assertions: subjects disjoint across test/dev and train/val, every valid
   clip assigned exactly once, duplicates together. Flags (not errors): classes
   missing or thin in a split, classes with few subjects, unknown subjects.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ------------------------------------------------------------ validity rule
@dataclass
class ValidityRule:
    """Explicit, logged rule for which clips enter the split.

    max_missing_pct: clips with a larger share of frames without a pose are
        excluded (the old silent filter was > 70%).
    min_frames: clips shorter than this are excluded.
    exclude_flags: manifest flags that exclude a clip.
    unknown_subject: "exclude" (default) or "own_group" (each clip without a
        subject_id becomes its own group; flagged as a leakage risk).
    """
    max_missing_pct: float = 70.0
    min_frames: int = 16
    exclude_flags: tuple[str, ...] = ("unreadable", "no_skeleton")
    unknown_subject: str = "exclude"

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def _flags(v) -> set[str]:
    if isinstance(v, str) and v.strip():
        return {f.strip() for f in v.split(";") if f.strip()}
    return set()


def apply_validity(manifest: pd.DataFrame, rule: ValidityRule):
    """Returns (kept, excluded); excluded has a 'reasons' column."""
    reasons = []
    for _, r in manifest.iterrows():
        why = []
        fl = _flags(r.get("flags", ""))
        for f in rule.exclude_flags:
            if f in fl:
                why.append(f"flag:{f}")
        frames = r.get("frames", np.nan)
        if pd.isna(frames) or frames < rule.min_frames:
            why.append(f"frames<{rule.min_frames}")
        miss = r.get("no_pose_pct", np.nan)
        if pd.isna(miss) or miss > rule.max_missing_pct:
            why.append(f"missing>{rule.max_missing_pct:g}%")
        sid = r.get("subject_id", "")
        if (pd.isna(sid) or str(sid).strip() == "") and rule.unknown_subject == "exclude":
            why.append("no_subject_id")
        reasons.append(";".join(why))
    m = manifest.copy()
    m["reasons"] = reasons
    return m[m.reasons == ""].drop(columns="reasons").reset_index(drop=True), \
        m[m.reasons != ""].reset_index(drop=True)


# ------------------------------------------------------------------ groups
def build_groups(df: pd.DataFrame) -> tuple[np.ndarray, list[list[str]]]:
    """Group id per clip: subject_id, merged across exact duplicates
    (union-find over shared video_sha256 / skeleton_sha256)."""
    n = len(df)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    keys = []
    for i, r in df.iterrows():
        sid = r.get("subject_id", "")
        sid = "" if pd.isna(sid) else str(sid).strip()
        keys.append(("subj", sid) if sid else ("clip", r["name"]))
    first = {}
    for i, k in enumerate(keys):
        if k in first:
            union(i, first[k])
        else:
            first[k] = i
    dup_sets = []
    for col in ("video_sha256", "skeleton_sha256"):
        if col not in df:
            continue
        for h, idx in df.groupby(col).groups.items():
            if isinstance(h, str) and h and len(idx) > 1:
                idx = list(idx)
                for j in idx[1:]:
                    union(idx[0], j)
                dup_sets.append(sorted(df.loc[idx, "name"]))
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots]), dup_sets


# --------------------------------------------------------------- splitting
@dataclass
class SplitConfig:
    test_fraction: float = 0.2      # ~1/n_test_folds of subjects go to test
    n_folds: int = 5                # train/val folds inside dev
    seed: int = 0
    min_per_class_test: int = 1
    min_per_class_val: int = 1
    min_subjects_per_class: int = 3
    # hard constraints on subject groups per class (data properties only, never
    # model results); seeds seed, seed+1, ... are tried until they hold.
    # 0 = no constraint (original behaviour: thin classes are only flagged)
    min_ids_per_class_test: int = 0
    min_ids_per_class_val: int = 0
    max_seed_tries: int = 1


def _min_ids_per_class(y, groups, idx, classes) -> int:
    """Smallest number of distinct subject groups any class has among idx."""
    return min(len(set(groups[idx][y[idx] == c])) for c in classes)


class SplitConstraintError(RuntimeError):
    pass


def _sgkf(y, groups, n_splits, seed):
    n_splits = max(2, min(n_splits, len(set(groups))))
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed) \
        .split(np.zeros(len(y)), y, groups)


def make_split(manifest: pd.DataFrame, rule: ValidityRule, cfg: SplitConfig) -> dict:
    kept, excluded = apply_validity(manifest, rule)
    groups, dup_sets = build_groups(kept)
    y = kept["class"].to_numpy()
    classes = sorted(manifest["class"].unique())

    # fixed test set: one fold of a seeded SGKF over subjects. The fold is chosen
    # from data properties only (most classes covered, then size closest to the
    # target), never from model results.
    # Seeds are tried in order until the test fold has min_ids_per_class_test subject
    # groups in every class (classes present in the valid data).
    n_test_folds = max(2, round(1 / cfg.test_fraction))
    present = sorted(set(y))
    best, test_seed = None, None
    for s in range(cfg.seed, cfg.seed + cfg.max_seed_tries):
        for k, (_, te) in enumerate(_sgkf(y, groups, n_test_folds, s)):
            if _min_ids_per_class(y, groups, te, present) < cfg.min_ids_per_class_test:
                continue
            cover = len(set(y[te]))
            size_err = abs(len(te) / len(y) - cfg.test_fraction)
            score = (-cover, size_err, k)
            if best is None or score < best[0]:
                best = (score, te)
        if best is not None:
            test_seed = s
            break
    if best is None:
        raise SplitConstraintError(
            f"no test fold with >= {cfg.min_ids_per_class_test} IDs per class in "
            f"{cfg.max_seed_tries} seeds")
    test_idx = np.sort(best[1])
    dev_idx = np.setdiff1d(np.arange(len(kept)), test_idx)

    # dev folds: first seed whose every val fold has min_ids_per_class_val groups
    # per class
    folds, dev_seed = None, None
    yd, gd = y[dev_idx], groups[dev_idx]
    for s in range(cfg.seed, cfg.seed + cfg.max_seed_tries):
        cand = list(_sgkf(yd, gd, cfg.n_folds, s))
        if all(_min_ids_per_class(yd, gd, va, present) >= cfg.min_ids_per_class_val
               for _, va in cand):
            folds = [{"train": sorted(kept.name.iloc[dev_idx[tr]]),
                      "val": sorted(kept.name.iloc[dev_idx[va]])} for tr, va in cand]
            dev_seed = s
            break
    if folds is None:
        raise SplitConstraintError(
            f"no {cfg.n_folds}-fold dev split with >= {cfg.min_ids_per_class_val} IDs per "
            f"class in every val fold in {cfg.max_seed_tries} seeds")

    split = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "rule": asdict(rule), "rule_sha256": rule.sha256(),
        "config": asdict(cfg),
        "seeds_used": {"test": test_seed, "dev_folds": dev_seed},
        "test": sorted(kept.name.iloc[test_idx]),
        "folds": folds,
        "excluded": [{"name": r["name"], "class": r["class"], "reasons": r["reasons"]}
                     for _, r in excluded.iterrows()],
        "duplicate_sets": dup_sets,
    }
    split["checks"] = check_split(split, kept, groups)
    split["flags"] = coverage_flags(split, kept, classes, cfg)
    split["stats"] = split_stats(split, kept)
    return split


# ------------------------------------------------------------------- checks
def check_split(split: dict, kept: pd.DataFrame, groups: np.ndarray) -> dict:
    """Hard leakage checks; raises AssertionError on any violation."""
    g = dict(zip(kept.name, groups))
    subj = dict(zip(kept.name, kept.get("subject_id", pd.Series([""] * len(kept)))))
    test = set(split["test"])
    dev = set(kept.name) - test
    assert test.isdisjoint(dev)
    assert test | dev == set(kept.name), "every valid clip must be assigned"
    assert not ({g[n] for n in test} & {g[n] for n in dev}), "group leak test/dev"
    s_test = {subj[n] for n in test if str(subj[n]).strip()}
    s_dev = {subj[n] for n in dev if str(subj[n]).strip()}
    assert s_test.isdisjoint(s_dev), "subject leak test/dev"
    excluded = {e["name"] for e in split["excluded"]}
    assert excluded.isdisjoint(test | dev), "excluded clip was assigned"
    for k, f in enumerate(split["folds"]):
        tr, va = set(f["train"]), set(f["val"])
        assert tr.isdisjoint(va) and tr | va == dev, f"fold {k} must partition dev"
        assert not ({g[n] for n in tr} & {g[n] for n in va}), f"group leak fold {k}"
        assert {subj[n] for n in tr if str(subj[n]).strip()}.isdisjoint(
            {subj[n] for n in va if str(subj[n]).strip()}), f"subject leak fold {k}"
    for ds in split["duplicate_sets"]:
        ds = [n for n in ds if n in g]
        sides = {"test" if n in test else "dev" for n in ds}
        assert len(sides) <= 1, f"duplicates split across test/dev: {ds}"
    return {"subjects_disjoint": True, "all_valid_assigned": True,
            "duplicates_together": True, "n_folds": len(split["folds"])}


def coverage_flags(split, kept, classes, cfg) -> list[str]:
    flags = []
    cls = dict(zip(kept.name, kept["class"]))
    for c in classes:
        n_sub = kept.loc[kept["class"] == c, "subject_id"].astype(str).str.strip()
        n_sub = n_sub[n_sub != ""].nunique()
        if n_sub < cfg.min_subjects_per_class:
            flags.append(f"class {c}: only {n_sub} known subjects")
        nt = sum(cls[n] == c for n in split["test"])
        if nt < cfg.min_per_class_test:
            flags.append(f"class {c}: {nt} clips in test")
        for k, f in enumerate(split["folds"]):
            nv = sum(cls[n] == c for n in f["val"])
            if nv < cfg.min_per_class_val:
                flags.append(f"class {c}: {nv} clips in val fold {k}")
    unknown = kept["subject_id"].astype(str).str.strip().eq("").sum() \
        if "subject_id" in kept else len(kept)
    if unknown:
        flags.append(f"{unknown} clips without subject_id grouped individually "
                     f"(possible subject leakage)")
    if split["duplicate_sets"]:
        flags.append(f"{len(split['duplicate_sets'])} sets of duplicate clips kept together")
    return flags


def split_stats(split, kept) -> dict:
    k = kept.set_index("name")

    def stats(names):
        d = k.loc[sorted(names)]
        frames = d["frames"].sum()
        out = {"clips": len(d), "subjects": d["subject_id"].astype(str).str.strip()
               .replace("", np.nan).nunique(), "frames": int(frames),
               "per_class": d["class"].value_counts().sort_index().to_dict()}
        if "no_pose" in d:
            out["missed_frame_pct"] = round(100 * d["no_pose"].sum() / max(frames, 1), 2)
        if "multi_person" in d:
            out["multi_person_frame_pct"] = round(100 * d["multi_person"].sum() / max(frames, 1), 2)
        return out

    dev = set(k.index) - set(split["test"])
    return {"test": stats(split["test"]), "dev": stats(dev),
            "folds": [{"train": stats(f["train"]), "val": stats(f["val"])}
                      for f in split["folds"]]}


# ---------------------------------------------------------------- persisting
def split_test_sha256(split: dict) -> str:
    return hashlib.sha256("\n".join(sorted(split["test"])).encode()).hexdigest()


def save_split(split: dict, path: Path, allow_new_test: bool = False) -> Path:
    """Write split JSON. Refuses to change an existing test set unless
    allow_new_test=True (which is recorded in the file)."""
    path = Path(path)
    split["test_sha256"] = split_test_sha256(split)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("test_sha256") != split["test_sha256"]:
            if not allow_new_test:
                raise RuntimeError(
                    f"{path} holds a different test set; the test set is fixed. "
                    f"Use allow_new_test=True only with a recorded reason.")
            split["replaced_test_sha256"] = old.get("test_sha256")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2, default=str), encoding="utf-8")
    return path


class TestSetGuard:
    """Records every access to the held-out test set next to the split file
    and refuses a second evaluation unless explicitly re-authorised."""

    __test__ = False  # not a pytest test class

    def __init__(self, split_path: Path):
        self.split_path = Path(split_path)
        self.log_path = self.split_path.with_name(self.split_path.stem + "_test_access.json")

    def accesses(self) -> list[dict]:
        if self.log_path.exists():
            return json.loads(self.log_path.read_text(encoding="utf-8"))
        return []

    def open(self, run_id: str, purpose: str, reauthorise_reason: str | None = None):
        split = json.loads(self.split_path.read_text(encoding="utf-8"))
        log = [a for a in self.accesses() if a["test_sha256"] == split["test_sha256"]]
        if log and not reauthorise_reason:
            raise PermissionError(
                f"test set already evaluated by {log[0]['run_id']} on {log[0]['time']}; "
                f"pass reauthorise_reason to evaluate again (it is logged)")
        entry = {"run_id": run_id, "purpose": purpose,
                 "time": datetime.now().isoformat(timespec="seconds"),
                 "test_sha256": split["test_sha256"],
                 "reauthorise_reason": reauthorise_reason}
        self.log_path.write_text(json.dumps(self.accesses() + [entry], indent=2),
                                 encoding="utf-8")
        return list(split["test"])


# ------------------------------------------------------------- class lists
def classes_from_split(manifest: pd.DataFrame, split: dict) -> list[str]:
    """Classes of the split (from the dev clips of all folds; the test list is
    not read), so a manifest that covers more classes cannot add output units."""
    dev = set()
    for f in split["folds"]:
        dev |= set(f["train"]) | set(f["val"])
    cls = manifest.set_index("name").loc[sorted(dev), "class"]
    return sorted(cls.unique())


def classes_missing(manifest: pd.DataFrame, names, classes) -> list[str]:
    """Classes with no clip among names (e.g. a val fold)."""
    have = set(manifest.set_index("name").loc[list(names), "class"])
    return [c for c in classes if c not in have]


# ------------------------------------------------------- extra training data
def select_extra_train(extra: pd.DataFrame, split: dict, fold: int,
                       subject_of: dict) -> tuple[list[str], list[str]]:
    """Extra clips (e.g. newly collected videos) are added to the TRAIN part of a
    fold only. extra: DataFrame with columns name, subject_id. subject_of: subject
    id of every split clip. Returns (kept names, dropped names): clips whose subject
    is in this fold's val are dropped (same person in train and val). A clip whose
    subject is a test subject, or whose name is a split clip, raises (never allowed)."""
    test_ids = {subject_of[n] for n in split["test"]}
    val_ids = {subject_of[n] for n in split["folds"][fold]["val"]}
    split_names = set(split["test"]) | {n for f in split["folds"] for n in f["val"]}
    bad = extra[extra["subject_id"].isin(test_ids)]
    if len(bad):
        raise ValueError(f"extra clips carry test subject IDs: {bad['name'].tolist()}")
    clash = set(extra["name"]) & split_names
    if clash:
        raise ValueError(f"extra clip names collide with split clips: {sorted(clash)}")
    if (extra["subject_id"].astype(str).str.strip() == "").any():
        raise ValueError("extra clips without subject_id")
    drop = extra["subject_id"].isin(val_ids)
    return sorted(extra.loc[~drop, "name"]), sorted(extra.loc[drop, "name"])
