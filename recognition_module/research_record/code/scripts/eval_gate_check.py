"""Score the quality gate and person selection from the blind labels.

Sheet A (gate). Bad skeleton = W (strict) or W/P (lenient); U is excluded.
  precision   = share of REJECTED frames that are bad
  bad rate    = share of ACCEPTED frames that are bad (what the gate misses)
  recall      = estimated share of ALL bad frames the gate rejects, weighting
                the two samples by the population sizes in sheet_info.json
  95% CIs: bootstrap that resamples whole CLIPS (frames of one clip are not
  independent); item-level Wilson intervals are reported alongside.
Sheet B (selection). Label = number of the exerciser's pose (1-based) or 0 if
none. A method is right if it picks that pose (or nothing when the label is 0).
Methods: pose0, tracks (pose matching, no stitching), tracks (centre + stitching).

  python scripts/eval_gate_check.py --dir results/stage_3_gate_check
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import TrackConfig, load_candidates, select_exerciser  # noqa: E402

TRACK_VARIANTS = {
    "tracks_pose_nostitch": TrackConfig(match_on="pose", match_dist=0.6, stitch_dist=0),
    "tracks_centre_stitch": TrackConfig(),
}


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def cluster_resample(rng, clusters):
    """Indices of a bootstrap sample that resamples whole clips."""
    uniq = np.unique(clusters)
    by = {c: np.where(clusters == c)[0] for c in uniq}
    return np.concatenate([by[c] for c in rng.choice(uniq, len(uniq))])


def cluster_ci(values, clusters, n_boot=5000, seed=0):
    values = np.asarray(values, float)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    b = [values[cluster_resample(rng, clusters)].mean() for _ in range(n_boot)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def gate_scores(df, n_acc, n_rej, bad_labels, n_boot=5000, seed=0):
    d = df[df["label"].isin(["C", "P", "W"])].copy()
    d["bad"] = d["label"].isin(bad_labels)
    rej, acc = d[d["gate"] == "rejected"], d[d["gate"] == "accepted"]
    prec = rej["bad"].mean() if len(rej) else float("nan")
    miss = acc["bad"].mean() if len(acc) else float("nan")

    def recall(p, m):
        caught, missed = p * n_rej, m * n_acc
        return caught / (caught + missed) if caught + missed > 0 else float("nan")

    rng = np.random.default_rng(seed)
    rb, ab = rej["bad"].to_numpy(float), acc["bad"].to_numpy(float)
    rc, ac = rej["clip"].to_numpy(), acc["clip"].to_numpy()
    boot = [recall(rb[cluster_resample(rng, rc)].mean(), ab[cluster_resample(rng, ac)].mean())
            for _ in range(n_boot)] if len(rb) and len(ab) else []
    out = {
        "bad_labels": bad_labels, "n_rejected_labelled": int(len(rej)),
        "n_accepted_labelled": int(len(acc)),
        "clips_rejected_sample": int(len(set(rc))), "clips_accepted_sample": int(len(set(ac))),
        "precision": float(prec), "precision_ci95_clip_bootstrap": cluster_ci(rb, rc),
        "precision_ci95_wilson_items": wilson(int(rb.sum()), len(rb)),
        "bad_rate_in_accepted": float(miss),
        "bad_rate_in_accepted_ci95_clip_bootstrap": cluster_ci(ab, ac),
        "bad_rate_in_accepted_ci95_wilson_items": wilson(int(ab.sum()), len(ab)),
        "recall_est": float(recall(prec, miss)),
        "recall_ci95_clip_bootstrap": [float(np.nanpercentile(boot, 2.5)),
                                       float(np.nanpercentile(boot, 97.5))] if boot else None,
        "population": {"accepted": n_acc, "rejected": n_rej},
    }
    per_reason = {}
    for _, r in rej.iterrows():
        for reason in str(r["reasons"]).split("+"):
            per_reason.setdefault(reason, []).append(bool(r["bad"]))
    out["precision_by_reason"] = {k: {"n": len(v), "precision": float(np.mean(v))}
                                  for k, v in sorted(per_reason.items())}
    lm = acc[acc["lower_masked"].astype(str) == "True"]
    out["accepted_lower_masked"] = {"n": int(len(lm)),
                                    "bad_rate": float(lm["bad"].mean()) if len(lm) else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/stage_3_gate_check")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    a = ap.parse_args()
    d = REPO / a.dir
    info = json.loads((d / "sheet_info.json").read_text(encoding="utf-8"))
    report = {}

    la = pd.read_csv(d / "A_labels.csv", dtype=str, encoding="utf-8-sig").fillna("")
    ka = pd.read_csv(d / "A_key.csv")
    A = ka.merge(la, on="item")
    A["label"] = A["label"].str.strip().str.upper()
    bad_vals = sorted(set(A["label"]) - {"C", "P", "W", "U", ""})
    if bad_vals:
        sys.exit(f"invalid labels in A_labels.csv: {bad_vals}")
    report["A_label_counts"] = A["label"].replace("", "unlabelled").value_counts().to_dict()
    pop = info["population"]
    for name, bl in (("strict_W", ["W"]), ("lenient_WP", ["W", "P"])):
        report[f"gate_{name}"] = gate_scores(A, pop["accepted_frames"], pop["rejected_frames"], bl)

    lb_path = d / "B_labels.csv"
    if lb_path.exists():
        lb = pd.read_csv(lb_path, dtype=str, encoding="utf-8-sig").fillna("")
        B = pd.read_csv(d / "B_key.csv").merge(lb, on="item")
        B["label"] = B["label"].str.strip().str.upper()
        B = B[B["label"].str.fullmatch(r"\d+")]
        if len(B):
            choices = {m: {} for m in ["pose0", *TRACK_VARIANTS]}
            for clip in B["clip"].unique():
                cands = load_candidates(REPO / a.skeletons / clip)
                for m, cfg in TRACK_VARIANTS.items():
                    choices[m][clip] = select_exerciser(cands, cfg)[0]
            # duplicate = both poses on the exerciser (note "dup"): any pose is the right person
            dup = B["note"].str.strip().str.lower().eq("dup").to_numpy()
            clips = B["clip"].to_numpy()
            res = {}
            for m in choices:
                exact, person = [], []
                for i, (_, r) in enumerate(B.iterrows()):
                    pick = 1 if m == "pose0" else \
                        int(choices[m][r["clip"]][int(r["frame"])]) + 1
                    exact.append(pick == int(r["label"]))
                    person.append(pick in (1, 2) if dup[i] else pick == int(r["label"]))
                k = int(np.sum(exact))
                res[m] = {"n": len(exact), "clips": int(B["clip"].nunique()),
                          "accuracy": k / len(exact),
                          "ci95_clip_bootstrap": cluster_ci(exact, clips),
                          "ci95_wilson_items": wilson(k, len(exact)),
                          "person_level_accuracy": float(np.mean(person)),
                          "person_level_ci95_clip_bootstrap": cluster_ci(person, clips)}
            report["selection"] = res
            report["selection_note"] = ("accuracy: picked the labelled pose; person_level: "
                                        "for duplicates (note 'dup') any pose on the exerciser counts")
            report["B_duplicates"] = int(dup.sum())
            report["B_label_counts"] = B["label"].value_counts().to_dict()

    (d / "gate_check_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
