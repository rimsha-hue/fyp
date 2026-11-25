"""Per-class report of a subject split (UTF-8 CSV): clips, subject IDs, largest-ID share
and camera_view counts for test, dev and every train/val fold; plus flags for
classes with fewer than --min-ids IDs and for any (split, class) where one ID holds
more than --max-share of the clips.

  python scripts/split_report.py --split results/stage_1b_class_subset/split/split.json \
      --manifest results/stage_1b_class_subset/split/manifest.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
VIEWS = ["front_or_back", "side", "oblique"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--min-ids", type=int, default=6)
    ap.add_argument("--max-share", type=float, default=0.40)
    a = ap.parse_args()
    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    m = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str}).fillna(
        {"camera_view": "", "subject_id": ""}).set_index("name")

    parts = [("test", split["test"])]
    test = set(split["test"])
    dev = sorted(n for f in split["folds"] for n in f["val"])
    parts.append(("dev", dev))
    for k, f in enumerate(split["folds"]):
        parts += [(f"fold{k}_train", f["train"]), (f"fold{k}_val", f["val"])]

    rows, flags = [], []
    for part, names in parts:
        d = m.loc[sorted(names)]
        for cls, g in d.groupby("class"):
            vc = g["subject_id"].value_counts()
            share = vc.iloc[0] / len(g)
            row = {"split": part, "class": cls, "clips": len(g), "ids": len(vc),
                   "largest_id": vc.index[0], "largest_id_share_pct": round(100 * share, 1)}
            row.update({v: int((g["camera_view"] == v).sum()) for v in VIEWS})
            rows.append(row)
            if share > a.max_share:
                flags.append(f"{part} / {cls}: {vc.index[0]} holds {vc.iloc[0]} of {len(g)} "
                             f"clips ({100 * share:.0f}%)")
    rep = pd.DataFrame(rows)

    valid = m.loc[sorted(test | set(dev))]
    per = valid.groupby("class").agg(clips=("subject_id", "size"), ids=("subject_id", "nunique"))
    per["largest_id_share_pct"] = valid.groupby("class")["subject_id"].agg(
        lambda s: round(100 * s.value_counts().iloc[0] / len(s), 1))
    for cls, r in per.iterrows():
        if r["ids"] < a.min_ids:
            flags.insert(0, f"class {cls}: only {r['ids']} IDs (< {a.min_ids})")
    cross = valid.groupby("subject_id")["class"].nunique()
    out = (REPO / a.split).parent
    rep.to_csv(out / "split_per_class.csv", index=False, encoding="utf-8")
    per.to_csv(out / "ids_per_class.csv", encoding="utf-8")
    (out / "split_flags.txt").write_text("\n".join(flags or ["none"]) + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print("IDs per class (valid clips):\n" + per.to_string())
    print(f"\nIDs spanning 2+ classes: {(cross > 1).sum()} of {len(cross)}")
    print("\n" + rep[rep["split"].isin(["test", "dev", "fold0_train", "fold0_val"])]
          .to_string(index=False))
    print("\nflags:\n  " + "\n  ".join(flags or ["none"]))


if __name__ == "__main__":
    main()
