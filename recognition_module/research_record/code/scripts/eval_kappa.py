"""Inter-rater agreement between labeller 1 (A_labels/B_labels) and labeller 2
(kappa/K_labels.csv) on the 50-item subset. UTF-8 JSON output.

Sheet A: Cohen's kappa on C/P/W (items with U from either labeller excluded)
and on the binary bad (P/W) vs correct (C) used by the gate evaluation.
Sheet B: Cohen's kappa on the chosen pose number (0/1/2; U excluded).
95% CIs by bootstrap over items.

  python scripts/eval_kappa.py --dir results/stage_3_gate_check
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[1]


def kappa_ci(y1, y2, n_boot=5000, seed=0):
    y1, y2 = np.asarray(y1), np.asarray(y2)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y1), len(y1))
        if len(set(y1[i]) | set(y2[i])) > 1:
            vals.append(cohen_kappa_score(y1[i], y2[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def agree(y1, y2):
    if len(y1) == 0:
        return {"n": 0}
    return {"n": int(len(y1)), "raw_agreement": float(np.mean(np.asarray(y1) == np.asarray(y2))),
            "kappa": float(cohen_kappa_score(y1, y2)), "kappa_ci95": kappa_ci(y1, y2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/stage_3_gate_check")
    a = ap.parse_args()
    d = REPO / a.dir

    def read(p):
        x = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
        x["label"] = x["label"].str.strip().str.upper()
        return x

    key = pd.read_csv(d / "kappa/K_key.csv")
    second = read(d / "kappa/K_labels.csv")[["item", "label"]].rename(columns={"label": "l2"})
    first = pd.concat([read(d / "A_labels.csv"), read(d / "B_labels.csv")])[["item", "label"]]
    first = first.rename(columns={"item": "orig_item", "label": "l1"})
    m = key.merge(second, on="item").merge(first, on="orig_item")
    if (m["l2"] == "").any():
        print(f"warning: {int((m['l2'] == '').sum())} items unlabelled by labeller 2")

    A = m[(m["sheet"] == "A") & m["l1"].isin(list("CPW")) & m["l2"].isin(list("CPW"))]
    B = m[(m["sheet"] == "B") & m["l1"].str.fullmatch(r"\d") & m["l2"].str.fullmatch(r"\d")]
    report = {
        "A_three_class_CPW": agree(A["l1"], A["l2"]),
        "A_binary_bad_vs_correct": agree(A["l1"] != "C", A["l2"] != "C"),
        "A_confusion": pd.crosstab(A["l1"], A["l2"]).to_dict(),
        "B_pose_choice": agree(B["l1"], B["l2"]),
        "excluded_U_or_blank": int(len(m) - len(A) - len(B)),
    }
    (d / "kappa/kappa_results.json").write_text(json.dumps(report, indent=2, default=str),
                                                encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
