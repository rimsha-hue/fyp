"""Clip-level metrics with subject-cluster bootstrap CIs.

Windows of one clip, and clips of one subject, are not independent, so the
CI resamples SUBJECTS (falls back to clips when subjects are unknown).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def aggregate_clips(window_scores: np.ndarray, window_clip: np.ndarray):
    """Mean of the window scores per clip (softmax probabilities or logits).
    Returns (clip_ids, clip_scores)."""
    ids = np.unique(window_clip)
    scores = np.stack([window_scores[window_clip == i].mean(0) for i in ids])
    return ids, scores


def summarise(y_true, y_pred, num_class: int, groups=None, n_boot: int = 2000,
              seed: int = 0, min_support: int = 3, macro_over: str = "all") -> dict:
    """macro_over: "all" = macro-F1 over all num_class labels (a class absent
    from y_true scores 0); "present" = only classes present in y_true (the
    absent ones are listed in classes_absent and marked in per_class)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(num_class))
    if macro_over not in ("all", "present"):
        raise ValueError("macro_over must be 'all' or 'present'")
    present = sorted(int(c) for c in set(y_true.tolist()))
    macro_labels = labels if macro_over == "all" else present
    out = {
        "n": int(len(y_true)),
        "top1": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=macro_labels, average="macro",
                                   zero_division=0)),
        "macro_over": macro_over,
        "classes_absent": [c for c in labels if c not in present],
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted",
                                      zero_division=0)),
    }
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 zero_division=0)
    out["per_class"] = [{"class": c, "precision": float(p[c]), "recall": float(r[c]),
                         "f1": float(f[c]), "support": int(s[c]),
                         "note": "absent from set" if s[c] == 0 else
                         "insufficient data" if s[c] < min_support else ""}
                        for c in labels]
    out["confusion"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    groups = np.arange(len(y_true)) if groups is None else np.asarray(groups)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    t1, mf = [], []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, len(uniq))])
        yt, yp = y_true[pick], y_pred[pick]
        t1.append((yt == yp).mean())
        mf.append(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0))
    out["top1_ci95"] = [float(np.percentile(t1, 2.5)), float(np.percentile(t1, 97.5))]
    out["macro_f1_ci95"] = [float(np.percentile(mf, 2.5)), float(np.percentile(mf, 97.5))]
    out["bootstrap_unit"] = "subject" if len(uniq) < len(y_true) else "clip"
    return out
