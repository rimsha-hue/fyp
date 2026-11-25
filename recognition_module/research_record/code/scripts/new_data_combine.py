"""New data v3 = YouTube batch v2 (2026-11-11) + Instagram batch part 1 (2026-11-20), as ONE
--extra-train manifest and ONE --extra-skeletons-root, so scripts/train_research.py needs no
change. Clip folders are COPIED (sources unchanged); refuses to write into an existing root.
Nothing is trained.

  python scripts/new_data_combine.py
  python scripts/new_data_combine.py --only deadlift/new_deadlift_05 deadlift/new_deadlift_11
      (2026-11-20 rebuild after the deadlift_05 re-cut and the deadlift_11 tracks exception)
  -> train with: --extra-train results/stage_4_new_data_v3/extra_train_manifest_v3.csv
                 --extra-skeletons-root data/processed/skeletons_v2_new_v3_train
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=[
        "results/stage_4_new_data/v2/extra_train_manifest.csv=data/processed/skeletons_v2_new_clips_v2",
        "results/stage_4_new_data_v3/extra_train_manifest.csv=data/processed/skeletons_v2_new_v3_clips"])
    ap.add_argument("--root", default="data/processed/skeletons_v2_new_v3_train")
    ap.add_argument("--out", default="results/stage_4_new_data_v3/extra_train_manifest_v3.csv")
    ap.add_argument("--only", nargs="*", default=[],
                    help="re-copy only clips whose name starts with one of these (old copies "
                         "removed first); the manifest is rewritten in full")
    a = ap.parse_args()
    root = REPO / a.root
    if a.only:
        for d in [p for p in root.glob("*/*") if any(f"{p.parent.name}/{p.name}".startswith(o)
                                                     for o in a.only)]:
            shutil.rmtree(d)
    elif root.exists() and any(root.rglob("*.json")):
        sys.exit(f"{root} exists; refusing to overwrite")
    frames = []
    for part in a.parts:
        man, src = part.split("=")
        m = pd.read_csv(REPO / man, dtype={"subject_id": str})
        m["batch"] = Path(man).parent.name
        for n in m["name"]:
            if not a.only or any(n.startswith(o) for o in a.only):
                shutil.copytree(REPO / src / n, root / n)
        frames.append(m)
        print(f"{man}: {len(m)} clips copied from {src}")
    full = pd.concat(frames, ignore_index=True)
    assert not full["name"].duplicated().any(), "clip name in two batches"
    full.to_csv(REPO / a.out, index=False, encoding="utf-8")
    print(f"{len(full)} clips -> {a.out}; skeletons -> {a.root}")
    print(full.groupby(["class", "batch"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
