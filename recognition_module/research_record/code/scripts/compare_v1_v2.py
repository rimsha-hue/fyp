"""Compare v1 and v2 skeleton audits (UTF-8 outputs).

Per class: videos, frames, missing-frame % in v1 and v2, clips above the old
70% line, multi-person frames. Per clip: every clip whose missing-frame count
went UP in v2 (worse), plus the biggest improvements.

  python scripts/compare_v1_v2.py --v1 results/stage_0_original/audit_per_video.csv \
      --v2 results/stage_0b_v2/audit_per_video.csv --out-dir results/stage_0b_v2
"""
import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="results/stage_0_original/audit_per_video.csv")
    ap.add_argument("--v2", default="results/stage_0b_v2/audit_per_video.csv")
    ap.add_argument("--out-dir", default="results/stage_0b_v2")
    a = ap.parse_args()
    v1, v2 = pd.read_csv(REPO / a.v1), pd.read_csv(REPO / a.v2)
    m = v1.merge(v2, on=["class", "video"], suffixes=("_v1", "_v2"), how="outer",
                 indicator=True)
    assert (m["_merge"] == "both").all(), m[m["_merge"] != "both"][["class", "video"]]
    assert (m.frames_v1 == m.frames_v2).all(), "frame counts differ between v1 and v2"
    m["delta_no_pose"] = m.no_pose_v2 - m.no_pose_v1

    rows = []
    for c, g in m.groupby("class"):
        f = g.frames_v1.sum()
        rows.append({
            "class": c, "videos": len(g), "frames": f,
            "missing_pct_v1": round(100 * g.no_pose_v1.sum() / f, 1),
            "missing_pct_v2": round(100 * g.no_pose_v2.sum() / f, 1),
            "clips_over_70pct_v1": int((g.no_pose_pct_v1 > 70).sum()),
            "clips_over_70pct_v2": int((g.no_pose_pct_v2 > 70).sum()),
            "clips_worse": int((g.delta_no_pose > 0).sum()),
            "multi_person_v1": int(g.multi_person_v1.sum()),
            "multi_person_v2": int(g.multi_person_v2.sum()),
        })
    t = pd.DataFrame(rows)
    f = m.frames_v1.sum()
    t.loc[len(t)] = {
        "class": "TOTAL", "videos": len(m), "frames": f,
        "missing_pct_v1": round(100 * m.no_pose_v1.sum() / f, 2),
        "missing_pct_v2": round(100 * m.no_pose_v2.sum() / f, 2),
        "clips_over_70pct_v1": int((m.no_pose_pct_v1 > 70).sum()),
        "clips_over_70pct_v2": int((m.no_pose_pct_v2 > 70).sum()),
        "clips_worse": int((m.delta_no_pose > 0).sum()),
        "multi_person_v1": int(m.multi_person_v1.sum()),
        "multi_person_v2": int(m.multi_person_v2.sum()),
    }
    out = REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "compare_v1_v2_per_class.csv", index=False, encoding="utf-8")
    cols = ["class", "video", "frames_v1", "no_pose_v1", "no_pose_v2", "delta_no_pose",
            "no_pose_pct_v1", "no_pose_pct_v2", "multi_person_v1", "multi_person_v2"]
    worse = m[m.delta_no_pose > 0].sort_values("delta_no_pose", ascending=False)[cols]
    worse.to_csv(out / "clips_worse_in_v2.csv", index=False, encoding="utf-8")
    m.sort_values("delta_no_pose")[cols].head(20).to_csv(
        out / "clips_most_improved_in_v2.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    print(f"\n{len(worse)} clips worse in v2:")
    print(worse.to_string(index=False))


if __name__ == "__main__":
    main()
