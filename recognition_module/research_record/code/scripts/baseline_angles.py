"""Stage 2 classical baseline: joint-angle statistics + logistic regression / kNN.

Same split, folds, preprocessing cache and metrics as train_research.py, so
EfficientGCN has an honest non-deep reference. Per clip: angle time series
(elbows, shoulders, hips, knees, trunk inclination) and the vertical
direction of forearm/upper-arm/thigh/trunk, summarised by mean, std, min, max,
10/90 percentiles and mean |velocity| over present frames. Hyper-parameters
are chosen on the fold's VAL set; the test set only with --evaluate-test.

  python scripts/baseline_angles.py --manifest results/stage_1_split/manifest.csv \
      --split results/stage_1_split/split.json --fold 0 --out results/stage_2_baseline/angles_fold0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.dataset_v2 import DataConfig, load_or_build  # noqa: E402
from src.research.metrics import summarise  # noqa: E402
from src.research.preprocess import PreprocessConfig  # noqa: E402
from src.research.skeleton_layout import BodyLayout  # noqa: E402
from src.research.split import TestSetGuard  # noqa: E402

ANGLES = [("left_shoulder", "left_elbow", "left_wrist"),
          ("right_shoulder", "right_elbow", "right_wrist"),
          ("left_hip", "left_shoulder", "left_elbow"),
          ("right_hip", "right_shoulder", "right_elbow"),
          ("left_shoulder", "left_hip", "left_knee"),
          ("right_shoulder", "right_hip", "right_knee"),
          ("left_hip", "left_knee", "left_ankle"),
          ("right_hip", "right_knee", "right_ankle")]
SEGMENTS = [("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
            ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
            ("left_hip", "left_knee"), ("right_hip", "right_knee"),
            ("mid_hip", "mid_shoulder")]


def clip_features(c: dict, L: BodyLayout) -> np.ndarray:
    j, m = c["joints"], c["mask"].astype(bool)
    if m.sum() < 2:
        return np.full(len(ANGLES + SEGMENTS) * 7, np.nan)
    j = j[m]
    series = []
    for a, b, d in ANGLES:
        u = j[:, L.index(a)] - j[:, L.index(b)]
        v = j[:, L.index(d)] - j[:, L.index(b)]
        cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-6)
        series.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    for a, b in SEGMENTS:   # angle to the vertical axis (world y points down/up per source)
        s = j[:, L.index(b)] - j[:, L.index(a)]
        series.append(np.degrees(np.arccos(np.clip(np.abs(s[:, 1]) /
                                                   (np.linalg.norm(s, axis=1) + 1e-6), 0, 1))))
    feats = []
    for s in series:
        feats += [s.mean(), s.std(), s.min(), s.max(), np.percentile(s, 10),
                  np.percentile(s, 90), np.abs(np.diff(s)).mean() if len(s) > 1 else 0.0]
    return np.array(feats, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skeletons-root", default="data/processed/skeletons_v2")
    ap.add_argument("--cache-root", default="data/processed/cache_research")
    ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--test-purpose", default="")
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str}).fillna({"subject_id": ""})
    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    classes = sorted(man["class"].unique())
    lab = {n: classes.index(c) for n, c in zip(man.name, man["class"])}
    subj = dict(zip(man.name, man.subject_id))
    fps = dict(zip(man.name, man.get("effective_fps", pd.Series(30.0, index=man.index))))
    fold = split["folds"][a.fold]
    dcfg = DataConfig(a.skeletons_root, pre=PreprocessConfig(target_fps=30.0))
    names = fold["train"] + fold["val"]
    clips = load_or_build(names, fps, dcfg, REPO, REPO / a.cache_root)
    L = BodyLayout()

    def xy(ns):
        X = np.stack([clip_features(clips[n], L) for n in ns])
        return X, np.array([lab[n] for n in ns])

    Xtr, ytr = xy(fold["train"])
    Xva, yva = xy(fold["val"])
    fill = np.nanmean(Xtr, 0)                     # imputation from TRAIN only
    Xtr, Xva = np.where(np.isnan(Xtr), fill, Xtr), np.where(np.isnan(Xva), fill, Xva)

    cands = [("logreg", C, make_pipeline(StandardScaler(), LogisticRegression(
        C=C, max_iter=5000, class_weight="balanced"))) for C in (0.01, 0.1, 1, 10)]
    cands += [("knn", k, make_pipeline(StandardScaler(), KNeighborsClassifier(k)))
              for k in (1, 3, 5, 9)]
    rows, best = [], None
    for kind, hp, model in cands:
        model.fit(Xtr, ytr)
        f1 = f1_score(yva, model.predict(Xva), labels=list(range(len(classes))),
                      average="macro", zero_division=0)
        rows.append({"model": kind, "hp": hp, "val_macro_f1": round(f1, 4)})
        if best is None or f1 > best[0]:
            best = (f1, kind, hp, model)
    pd.DataFrame(rows).to_csv(out / "val_selection.csv", index=False, encoding="utf-8")
    f1, kind, hp, model = best
    m = summarise(yva, model.predict(Xva), len(classes),
                  [subj.get(n) or n for n in fold["val"]])
    (out / "metrics_val.json").write_text(json.dumps(
        {k: v for k, v in m.items() if k not in ("per_class", "confusion")} |
        {"n_eval": m["n"], "model": kind, "hp": hp, "level": "clip"}, indent=2),
        encoding="utf-8")
    print(f"VAL (selection set): {kind} {hp}: top1 {m['top1']:.4f} "
          f"macro-F1 {m['macro_f1']:.4f} CI {m['macro_f1_ci95']}")

    if a.evaluate_test:
        names_test = TestSetGuard(REPO / a.split).open(run_id=str(out), purpose=a.test_purpose)
        clips.update(load_or_build(names_test, fps, dcfg, REPO, REPO / a.cache_root))
        Xte, yte = xy(names_test)
        Xte = np.where(np.isnan(Xte), fill, Xte)
        mt = summarise(yte, model.predict(Xte), len(classes),
                       [subj.get(n) or n for n in names_test])
        (out / "metrics_test.json").write_text(json.dumps(
            {k: v for k, v in mt.items() if k not in ("per_class", "confusion")} |
            {"n_eval": mt["n"], "model": kind, "hp": hp, "level": "clip"}, indent=2),
            encoding="utf-8")
        print(f"TEST (once): top1 {mt['top1']:.4f} macro-F1 {mt['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
