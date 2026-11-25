"""Verify that dropped_videos.csv == clips with pose_ratio < min_pose_ratio
== clips missing from the packaged train/eval pickles.

pose_ratio is computed the same way as gym_reader._load_clip: share of frames
with any non-zero joint coordinate in relative.npy. Also writes per-class
train/eval counts. Outputs (UTF-8) go to --out.
"""
import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rel", default="data/processed/skeletons_rel")
    ap.add_argument("--pkl_dir", default="data/npy_dataset/original/gym-xsub")
    ap.add_argument("--dropped_csv",
                    default="results/stage_0_original/dropped_videos.csv")
    ap.add_argument("--min_pose_ratio", type=float, default=0.3)
    ap.add_argument("--out", default="results/stage_0_original")
    args = ap.parse_args()

    ratios = {}
    for f in sorted((REPO / args.rel).glob("*/*/relative.npy")):
        x = np.load(f)
        ratios[f"{f.parent.parent.name}/{f.parent.name}"] = float(
            np.any(x != 0, axis=(1, 2)).mean())
    below = {k for k, r in ratios.items() if r < args.min_pose_ratio}

    packaged, per_split, split_names = set(), {}, {}
    for split in ("train", "eval"):
        with open(REPO / args.pkl_dir / f"{split}_label.pkl", "rb") as fh:
            names, labels = pickle.load(fh)[:2]
        packaged |= set(names)
        split_names[split] = set(names)
        per_split[split] = Counter(n.split("/")[0] for n in names)
    missing = set(ratios) - packaged

    with open(REPO / args.dropped_csv, encoding="utf-8") as fh:
        listed = {r["name"] for r in csv.DictReader(fh)}

    kept = [1 - r for k, r in ratios.items() if k not in below]
    dropped = [1 - r for k, r in ratios.items() if k in below]
    report = {
        "n_clips": len(ratios),
        "min_pose_ratio": args.min_pose_ratio,
        "n_below_threshold": len(below),
        "n_missing_from_pickles": len(missing),
        "n_in_dropped_csv": len(listed),
        "csv_equals_below": listed == below,
        "below_equals_missing": below == missing,
        "max_missing_pct_kept": round(100 * max(kept), 2),
        "min_missing_pct_dropped": round(100 * min(dropped), 2),
        "n_train": sum(per_split["train"].values()),
        "n_eval": sum(per_split["eval"].values()),
        "train_eval_overlap": len(split_names["train"] & split_names["eval"]),
    }
    out = REPO / args.out
    (out / "dropped_check.json").write_text(json.dumps(report, indent=2) + "\n",
                                            encoding="utf-8")
    classes = sorted({k.split("/")[0] for k in ratios})
    with open(out / "split_counts.csv", "w", encoding="utf-8",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "videos", "dropped", "train", "eval"])
        for c in classes:
            w.writerow([c, sum(k.startswith(c + "/") for k in ratios),
                        sum(k.startswith(c + "/") for k in below),
                        per_split["train"][c], per_split["eval"][c]])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
