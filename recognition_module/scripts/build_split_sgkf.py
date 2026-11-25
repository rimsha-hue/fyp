"""Subject-wise, class-stratified dev folds with the v3 clips as normal dev clips.

Rimsha, 2026-11-20. The test set is not changed: the new split file copies the test list
and test_sha256 of split.json (only the clip NAMES are read, never test data).

Dev pool = every val clip of the current split.json (= all dev clips) + every clip of
extra_train_manifest_v3.csv (37 YouTube v2 + 45 Instagram). Folds:
sklearn StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed),
groups = subject_id, y = the subject's main class (most clips; tie -> alphabetical).
Seed rule (fixed before looking): seed 0 unless some class has < 4 val clips in a fold;
then try seeds 0-9 and keep the one with the highest min val clips per class per fold
(tie -> lowest seed).

Outputs (--out):
  current_val_per_class_fold.csv       current split.json, dev val clips per class/fold
                                        (+ v3 train-only clips per class)
  seed_search.csv                      min clips per class per fold for seeds 0-9
  split_dev_sgkf_v3.json               A3 folds (all dev clips incl. v3)
  split_dev_sgkf_v3_no_instagram.json  A2 folds = the same folds without the 45 Instagram clips
  manifest_dev_v3.csv                  split manifest + v3 rows (name, class, subject_id, fps)
  val_per_class_fold.csv               new split: val clips and people per class/fold
  checks.json
--link-root also builds data/processed/skeletons_v2_dev_v3: one directory junction per DEV
clip (original from skeletons_v2, v3 from skeletons_v2_new_v3_train); no test clip is linked,
nothing is copied.

  python scripts/build_split_sgkf.py --out results/stage_6_sgkf_split --link-root
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.split import split_test_sha256  # noqa: E402

TEST_SHA = "9c5a19765c88064f18c09750418cc61fcd1184f578f5a5f66b2f24d637330790"
MIN_VAL = 4


def main_class(df):
    def pick(g):
        c = g["class"].value_counts()
        return sorted(c[c == c.max()].index)[0]
    return df.groupby("subject_id")[["class"]].apply(pick)


def make_folds(pool, y_subj, seed, k=5):
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    y = pool["subject_id"].map(y_subj).values
    folds = []
    for tr, va in sgkf.split(pool, y, groups=pool["subject_id"].values):
        folds.append({"train": sorted(pool.name.iloc[tr]), "val": sorted(pool.name.iloc[va])})
    return folds


def per_class_fold(pool, folds, what="clips"):
    rows = {}
    for k, f in enumerate(folds):
        v = pool[pool.name.isin(f["val"])]
        rows[k] = (v.groupby("class").size() if what == "clips"
                   else v.groupby("class").subject_id.nunique())
    t = pd.DataFrame(rows).reindex(sorted(pool["class"].unique())).fillna(0).astype(int)
    t.columns = [f"fold{k}" for k in t.columns]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="results/stage_1b_class_subset/split/split.json")
    ap.add_argument("--manifest", default="results/stage_1b_class_subset/split/manifest.csv")
    ap.add_argument("--v3", default="results/stage_4_new_data_v3/extra_train_manifest_v3.csv")
    ap.add_argument("--dev-root", default="data/processed/skeletons_v2")
    ap.add_argument("--v3-root", default="data/processed/skeletons_v2_new_v3_train")
    ap.add_argument("--link-root-dir", default="data/processed/skeletons_v2_dev_v3")
    ap.add_argument("--link-root", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)

    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    sha = split_test_sha256(split)
    assert sha == split["test_sha256"] == TEST_SHA, "test hash changed"
    print(f"test_sha256 (start) {sha[:8]}")

    man = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str})
    v3 = pd.read_csv(REPO / a.v3, dtype={"subject_id": str})
    v3["source"] = np.where(v3["batch"] == "v2", "youtube_v2", "instagram_v3")

    # 1. current state
    dev_names = sorted({n for f in split["folds"] for n in f["val"]})
    cur_dev = man[man.name.isin(dev_names)].assign(source="dev")
    cur = per_class_fold(cur_dev, split["folds"])
    cur["v3_train_only_youtube"] = v3[v3.source == "youtube_v2"].groupby("class").size()
    cur["v3_train_only_instagram"] = v3[v3.source == "instagram_v3"].groupby("class").size()
    cur = cur.fillna(0).astype(int)
    cur.to_csv(out / "current_val_per_class_fold.csv")
    print("\ncurrent split.json: val clips per class per fold (dev only) + v3 train-only clips")
    print(cur.to_string())

    # 2. dev pool
    keep = ["name", "class", "subject_id", "effective_fps", "source"]
    pool = pd.concat([cur_dev[keep], v3[keep]], ignore_index=True)
    assert pool.name.is_unique and (pool.subject_id.str.strip() != "").all()
    test_ids = set(man.set_index("name").loc[split["test"], "subject_id"])
    y_subj = main_class(pool)
    print(f"\ndev pool: {len(pool)} clips ({len(cur_dev)} dev + {len(v3)} v3), "
          f"{pool.subject_id.nunique()} subjects")

    # 3. seed rule
    search = []
    for seed in range(10):
        folds = make_folds(pool, y_subj, seed)
        search.append({"seed": seed, "min_val_clips": int(per_class_fold(pool, folds).values.min())})
    search = pd.DataFrame(search)
    search.to_csv(out / "seed_search.csv", index=False)
    if search.loc[search.seed == 0, "min_val_clips"].item() >= MIN_VAL:
        seed, why = 0, f"seed 0 has >= {MIN_VAL} val clips per class per fold"
    else:
        best = search.min_val_clips.max()
        seed = int(search[search.min_val_clips == best].seed.min())
        why = f"seed 0 below {MIN_VAL}; highest min over seeds 0-9 = {best}, lowest such seed"
    print(f"\nseed search (min val clips per class per fold): "
          f"{dict(zip(search.seed, search.min_val_clips))}\nchosen seed {seed}: {why}")
    folds = make_folds(pool, y_subj, seed)

    clips_t = per_class_fold(pool, folds, "clips")
    ppl_t = per_class_fold(pool, folds, "people")
    tab = pd.concat({"clips": clips_t, "people": ppl_t}, axis=1)
    tab.to_csv(out / "val_per_class_fold.csv")
    print("\nnew split: val clips / people per class per fold")
    print(tab.to_string())
    ig = set(pool[pool.source == "instagram_v3"].name)
    ig_t = per_class_fold(pool[~pool.name.isin(ig)], [
        {"train": [n for n in f["train"] if n not in ig], "val": [n for n in f["val"] if n not in ig]}
        for f in folds])
    print(f"\nmin val clips per class per fold: A3 {clips_t.values.min()}, "
          f"A2 (no Instagram) {ig_t.values.min()}")

    # checks
    fold_of = {}
    for k, f in enumerate(folds):
        for s in pool[pool.name.isin(f["val"])].subject_id.unique():
            fold_of.setdefault(s, set()).add(k)
    checks = {
        "seed": seed, "seed_reason": why,
        "subjects_in_more_than_one_fold": sorted(s for s, ks in fold_of.items() if len(ks) > 1),
        "test_subjects_in_dev_pool": sorted(set(pool.subject_id) & test_ids),
        "test_clips_in_dev_pool": sorted(set(pool.name) & set(split["test"])),
        "every_pool_clip_in_exactly_one_val": sorted(sum((f["val"] for f in folds), []))
        == sorted(pool.name),
        "train_val_disjoint": all(not set(f["train"]) & set(f["val"]) for f in folds),
        "min_val_clips_per_class_fold_A3": int(clips_t.values.min()),
        "min_val_clips_per_class_fold_A2": int(ig_t.values.min()),
        "subjects_with_several_classes": int((pool.groupby("subject_id")["class"].nunique() > 1).sum()),
        "pool": {"clips": len(pool), "subjects": int(pool.subject_id.nunique()),
                 "by_source": pool.source.value_counts().to_dict()},
    }
    ok = (not checks["subjects_in_more_than_one_fold"] and not checks["test_subjects_in_dev_pool"]
          and not checks["test_clips_in_dev_pool"] and checks["every_pool_clip_in_exactly_one_val"]
          and checks["train_val_disjoint"])
    checks["all_ok"] = ok
    (out / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print("\nchecks:", json.dumps({k: v for k, v in checks.items() if k != "pool"}, indent=1))
    if not ok:
        raise SystemExit("checks failed; nothing else written")

    # files
    base = {"created": pd.Timestamp.now().isoformat(timespec="seconds"),
            "made_by": "scripts/build_split_sgkf.py",
            "method": f"StratifiedGroupKFold(n_splits=5, shuffle=True, random_state={seed}); "
                      "groups = subject_id; y = subject's main class",
            "seed_reason": why, "dev_pool_from": [a.split, a.v3],
            "test": split["test"], "test_sha256": split["test_sha256"],
            "test_note": "copied from split.json (unchanged)"}
    a3 = {**base, "arm": "A3: all dev clips incl. v3 (YouTube + Instagram)", "folds": folds}
    a2 = {**base, "arm": "A2: same folds without the 45 Instagram clips (train and val)",
          "excluded_instagram": sorted(ig),
          "folds": [{"train": [n for n in f["train"] if n not in ig],
                     "val": [n for n in f["val"] if n not in ig]} for f in folds]}
    for name, s in [("split_dev_sgkf_v3.json", a3), ("split_dev_sgkf_v3_no_instagram.json", a2)]:
        assert split_test_sha256(s) == TEST_SHA
        (out / name).write_text(json.dumps(s, indent=2), encoding="utf-8")
    mrows = pd.concat([man, v3[["name", "class", "subject_id", "effective_fps", "source"]]],
                      ignore_index=True)
    mrows.to_csv(out / "manifest_dev_v3.csv", index=False)

    if a.link_root:
        import _winapi
        root = REPO / a.link_root_dir
        made = 0
        for r in pool.itertuples():
            src = REPO / (a.v3_root if r.source != "dev" else a.dev_root) / r.name
            dst = root / r.name
            assert src.is_dir(), src
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                _winapi.CreateJunction(str(src), str(dst))
                made += 1
        n = sum(1 for c in root.iterdir() for _ in c.iterdir())
        print(f"\n{root.relative_to(REPO)}: {n} clip junctions ({made} new); test clips linked: "
              f"{sum((root / t).exists() for t in split['test'])}")

    print(f"\ntest_sha256 (end) {split_test_sha256(json.loads((REPO / a.split).read_text(encoding='utf-8')))[:8]}")


if __name__ == "__main__":
    main()
