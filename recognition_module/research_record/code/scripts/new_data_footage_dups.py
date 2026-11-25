"""Frame-level duplicate-footage check of the new clips against every clip of the
10-class split (dev AND test). Read-only; nothing is trained or evaluated.

The Stage 4 step-1 check used 5 thumbnails per video and kept only the best Kaggle
match, which missed two re-uploads (chest fly machine_8..13 inside
chestfly_pecdeck_front_02, tricep pushdown_43 inside tricep_rope_front_01).
Here: every 2nd frame of each new clip and 5 evenly spaced frames of each split clip,
grey 48 x 27; for each split frame the smallest mean |difference| to any frame of the
new clip; a split clip is DUPLICATE FOOTAGE if the median over its 5 frames is below
--thr (identical footage ~0.5; different videos > 20).

  python scripts/new_data_footage_dups.py
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def thumb(f):
    im = cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return cv2.resize(im, (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/metadata/new_clips.csv")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--split", default="results/stage_1b_class_subset/split/split.json")
    ap.add_argument("--manifest", default="results/stage_1b_class_subset/split/manifest.csv")
    ap.add_argument("--thr", type=float, default=5.0)
    ap.add_argument("--out", default="results/stage_4_new_data/footage_dups.csv")
    a = ap.parse_args()
    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    test = set(split["test"])
    names = sorted(test | {n for f in split["folds"] for n in f["val"]})
    man = pd.read_csv(REPO / a.manifest, dtype=str).set_index("name")
    K, kof = [], []
    for n in names:
        fs = sorted((REPO / a.frames / n).glob("frame_*.jpg"))
        for t in np.linspace(0, len(fs) - 1, 5).round().astype(int):
            K.append(thumb(fs[t]))
            kof.append(n)
    K, kof = np.stack(K), np.array(kof)
    k2 = (K ** 2).sum(1)
    clips = pd.read_csv(REPO / a.clips)
    rows = []
    for c in clips.itertuples():
        fs = sorted((REPO / c.frames_dir).glob("frame_*.jpg"))[c.first_frame:c.last_frame + 1:2]
        N = np.stack([thumb(f) for f in fs])
        # nearest new frame per split frame by L2, then its mean |difference|
        d2 = k2[:, None] + (N ** 2).sum(1)[None] - 2 * K @ N.T
        j = d2.argmin(1)
        mad = np.abs(K - N[j]).mean(1)
        per = pd.Series(mad).groupby(kof).median()
        best = per.nsmallest(3)
        dup = per[per < a.thr]
        rows.append({"clip": c.name, "plan_id": c.plan_id,
                     "duplicate_of": ";".join(dup.index),
                     "duplicate_split": ";".join("test" if n in test else "dev"
                                                 for n in dup.index),
                     "duplicate_subjects": ";".join(sorted({man.loc[n, "subject_id"]
                                                            for n in dup.index})),
                     "nearest": "; ".join(f"{n} {v:.1f}" for n, v in best.items())})
        print(rows[-1]["clip"], "|", rows[-1]["duplicate_of"] or "-", "|", rows[-1]["nearest"],
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(REPO / a.out, index=False, encoding="utf-8")
    print(f"\n{(df.duplicate_of != '').sum()} clips with duplicate footage -> {a.out}")


if __name__ == "__main__":
    main()
