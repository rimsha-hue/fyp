"""Per-class data-quality table for choosing a class subset (read-only inputs).

One row per class. Uses NO model results (no accuracy, F1 or confusion):
  clips                  rows in data/metadata/subjects.csv (DRAFT ids, not yet reviewed)
  draft_subject_ids      distinct subject_id in the draft
  largest_id_share_pct   % of the class's clips that belong to its most frequent draft id
  no_pose_pct_v2         % of frames with no MediaPipe pose (skeletons_v2, from
                         results/stage_0b_v2/audit_per_video.csv)
  gate_rejected_pct      % of detected frames rejected by the current gate
                         (QualityConfig defaults, pose[0], lower-body masking)
  bad_or_missing_pct     (no pose + gate-rejected) / all frames
  lower_masked_pct       % of detected frames with hips off-screen (upper-body framing;
                         kept, lower body masked) - informative, not counted as bad
  split_screen_clips     data/metadata/known_issues.csv flag split_screen
  mostly_unusable_clips  clips where > 50% of frames have no pose or are gate-rejected
                         (automatic proxy for close-up / partial-body clips)
Note: the gate has high precision but low recall (results/stage_3_gate_check),
so gate_rejected_pct is a lower bound on wrong skeletons.

  python scripts/make_class_selection_table.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="data/metadata/subjects.csv")
    ap.add_argument("--audit", default="results/stage_0b_v2/audit_per_video.csv")
    ap.add_argument("--known-issues", default="data/metadata/known_issues.csv")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--out", default="data/metadata/class_selection_table.csv")
    ap.add_argument("--per-clip-out", default="",
                    help="optional per-clip gate counts (CSV)")
    ap.add_argument("--unusable", type=float, default=0.5)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = REPO / a.out
    if out.exists() and not a.force:
        sys.exit(f"{out} exists; use --force to rebuild it")

    sub = pd.read_csv(REPO / a.subjects, dtype=str, encoding="utf-8-sig").fillna("")
    audit = pd.read_csv(REPO / a.audit)
    known = pd.read_csv(REPO / a.known_issues)
    split = known[known["flag"] == "split_screen"]

    cfg, sk, rows = QualityConfig(), REPO / a.skeletons, []
    for r in audit.itertuples():
        g = gate_clip(sk / r[1] / r[2], cfg, selection="pose0")
        p, ok = g["present"], g["ok"]
        if len(p) != r.frames or int((~p).sum()) != r.no_pose:
            sys.exit(f"frame count mismatch for {r[1]}/{r[2]}")
        rows.append({"class": r[1], "video": r[2], "frames": len(p), "no_pose": int((~p).sum()),
                     "detected": int(p.sum()), "rejected": int((p & ~ok).sum()),
                     "lower_masked": int((g["lower_masked"] & ok).sum())})
    clip = pd.DataFrame(rows)
    clip["unusable"] = (clip["no_pose"] + clip["rejected"]) > a.unusable * clip["frames"]
    if a.per_clip_out:
        clip.to_csv(REPO / a.per_clip_out, index=False, encoding="utf-8")

    table = []
    for cls, s in sub.groupby("class"):
        c = clip[clip["class"] == cls]
        vc = s["subject_id"].value_counts()
        fr, det = c["frames"].sum(), c["detected"].sum()
        ss = split[split["class"] == cls]["video"].tolist()
        un = c.loc[c["unusable"], "video"].tolist()
        table.append({
            "class": cls, "clips": len(s), "clips_with_skeletons": len(c),
            "draft_subject_ids": s["subject_id"].nunique(),
            "largest_id": vc.index[0], "largest_id_clips": int(vc.iloc[0]),
            "largest_id_share_pct": round(100 * vc.iloc[0] / len(s), 1),
            "frames": int(fr),
            "no_pose_pct_v2": round(100 * c["no_pose"].sum() / fr, 1),
            "gate_rejected_pct": round(100 * c["rejected"].sum() / max(det, 1), 1),
            "bad_or_missing_pct": round(100 * (c["no_pose"].sum() + c["rejected"].sum()) / fr, 1),
            "lower_masked_pct": round(100 * c["lower_masked"].sum() / max(det, 1), 1),
            "split_screen_clips": len(ss),
            "mostly_unusable_clips": len(un),
            "flagged_clip_names": "; ".join(ss + [v for v in un if v not in ss]),
        })
    t = pd.DataFrame(table)
    t.to_csv(out, index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    print(t.drop(columns=["flagged_clip_names"]).to_string(index=False))
    print(f"\n{len(t)} classes -> {out}")


if __name__ == "__main__":
    main()
