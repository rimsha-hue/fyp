"""Make the Stage 1 subject-grouped split from a manifest (UTF-8 outputs).

Applies the logged validity rule, fixes a held-out test set by subject, and
makes StratifiedGroupKFold train/val folds inside the remaining dev set.
Refuses to change an existing test set unless --allow-new-test.

  python scripts/make_subject_split.py --manifest results/stage_1_split/manifest.csv \
      --out results/stage_1_split/split.json
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.split import (SplitConfig, SplitConstraintError, ValidityRule,  # noqa: E402
                                make_split, save_split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="results/stage_1_split/split.json")
    ap.add_argument("--max-missing-pct", type=float, default=70.0)
    ap.add_argument("--min-frames", type=int, default=16)
    ap.add_argument("--exclude-flags", nargs="*", default=["unreadable", "no_skeleton"])
    ap.add_argument("--unknown-subject", choices=["exclude", "own_group"], default="exclude")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--folds", type=int, nargs="+", default=[5],
                    help="dev fold counts to try in order (e.g. 5 3: fall back to 3 folds "
                         "if no 5-fold split meets --min-ids-val)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-tries", type=int, default=1,
                    help="seeds seed..seed+N-1 are tried until the ID constraints hold")
    ap.add_argument("--min-ids-test", type=int, default=0,
                    help="minimum subject IDs per class in the test set")
    ap.add_argument("--min-ids-val", type=int, default=0,
                    help="minimum subject IDs per class in every val fold")
    ap.add_argument("--allow-new-test", action="store_true")
    ap.add_argument("--reason", default="",
                    help="why the test set is replaced (required with --allow-new-test)")
    ap.add_argument("--classes", nargs="*", default=None,
                    help="restrict the split to these classes (default: all)")
    a = ap.parse_args()
    if a.allow_new_test and not a.reason.strip():
        sys.exit("--allow-new-test needs --reason")

    manifest = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str}).fillna(
        {"subject_id": "", "flags": ""})
    if a.classes:
        unknown = set(a.classes) - set(manifest["class"])
        if unknown:
            sys.exit(f"unknown classes: {sorted(unknown)}")
        manifest = manifest[manifest["class"].isin(a.classes)].reset_index(drop=True)
    rule = ValidityRule(a.max_missing_pct, a.min_frames, tuple(a.exclude_flags),
                        a.unknown_subject)
    split, tried = None, []
    for n_folds in a.folds:
        cfg = SplitConfig(a.test_fraction, n_folds, a.seed,
                          min_ids_per_class_test=a.min_ids_test,
                          min_ids_per_class_val=a.min_ids_val, max_seed_tries=a.seed_tries)
        try:
            split = make_split(manifest, rule, cfg)
            break
        except SplitConstraintError as e:
            tried.append(str(e))
            print(f"  {e}")
    if split is None:
        sys.exit("no split meets the constraints")
    split["fold_fallbacks"] = tried
    if a.allow_new_test:
        split["new_test_reason"] = a.reason
    out = save_split(split, REPO / a.out, a.allow_new_test)

    rows = [{"name": n, "set": "test", "fold": ""} for n in split["test"]]
    for k, f in enumerate(split["folds"]):
        rows += [{"name": n, "set": "val", "fold": k} for n in f["val"]]
    pd.DataFrame(rows).to_csv(out.with_name("split_assignments.csv"), index=False,
                              encoding="utf-8")
    pd.DataFrame(split["excluded"]).to_csv(out.with_name("excluded_clips.csv"),
                                           index=False, encoding="utf-8")
    summary = {k: split[k] for k in ("rule", "rule_sha256", "config", "seeds_used",
                                     "fold_fallbacks", "test_sha256", "checks", "flags",
                                     "stats")}
    for k in ("replaced_test_sha256", "new_test_reason"):
        if k in split:
            summary[k] = split[k]
    summary["classes"] = sorted(manifest["class"].unique())
    out.with_name("split_summary.json").write_text(json.dumps(summary, indent=2,
                                                              default=str), encoding="utf-8")
    s = split["stats"]
    print(f"excluded {len(split['excluded'])}; test {s['test']['clips']} clips / "
          f"{s['test']['subjects']} subjects; dev {s['dev']['clips']} clips")
    print("flags:\n  " + "\n  ".join(split["flags"] or ["none"]))


if __name__ == "__main__":
    main()
