"""Step 2 report for the new videos (CPU): per video % no-pose, % multi-person frames,
% gate-rejected (current gate, pose[0]), and overlay sheets (8 frames, pose[0] skeleton:
green accepted, orange rejected) for the --worst videos with the highest
no-pose% + gate-rejected%.

  python scripts/new_data_quality.py
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip  # noqa: E402

spec = importlib.util.spec_from_file_location("er", REPO / "scripts/error_review.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/metadata/video_metadata_new.csv")
    ap.add_argument("--resolved", default="data/metadata/new_videos_resolved.csv")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2_new")
    ap.add_argument("--frames", default="data/processed/frames_new")
    ap.add_argument("--out", default="results/stage_4_new_data/quality")
    ap.add_argument("--worst", type=int, default=10)
    a = ap.parse_args()
    out = REPO / a.out
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(REPO / a.meta)
    res = pd.read_csv(REPO / a.resolved).fillna("")
    # a file can have a removed duplicate row too: let the included row win
    res = res.sort_values("include", key=lambda s: s.astype(str) == "True")
    inc = dict(zip(res["file"], res["include"].astype(str)))
    why = dict(zip(res["file"], res["exclude_reason"]))
    pid = dict(zip(res["file"], res["id"]))
    cfg, rows, gates = QualityConfig(), [], {}
    for m in meta.itertuples():
        name = f"{m.exercise}/{m.video_name}"
        g = gate_clip(REPO / a.skeletons / name, cfg, selection="pose0")
        gates[name] = g
        p, ok = g["present"], g["ok"]
        rows.append({"video": name, "plan_id": pid.get(m.source_file, ""),
                     "included": inc.get(m.source_file, "False") == "True",
                     "exclude_reason": why.get(m.source_file, ""), "frames": len(p),
                     "no_pose_pct": round(100 * (~p).mean(), 1),
                     "multi_person_pct": round(100 * (g["n_candidates"] > 1).mean(), 1),
                     "gate_rejected_pct": round(100 * (p & ~ok).sum() / max(p.sum(), 1), 1)})
    df = pd.DataFrame(rows)
    df["bad_pct"] = df["no_pose_pct"] + df["gate_rejected_pct"]
    df = df.sort_values("bad_pct", ascending=False)
    df.to_csv(out / "per_video.csv", index=False, encoding="utf-8")
    worst = df[df["included"]].head(a.worst)
    for r in worst.itertuples():
        g = gates[r.video]
        ts = np.linspace(0, len(g["present"]) - 1, 8).round().astype(int)
        tiles = [er.frame_tile(REPO / a.frames, r.video, t, g["img"][t, :33], g["ok"][t],
                               r.video.split("/")[1][:22]) for t in ts]
        s = er.grid(tiles)
        s = np.vstack([er.banner(f"{r.plan_id} {r.video}: no-pose {r.no_pose_pct}%, "
                                 f"multi-person {r.multi_person_pct}%, gate-rejected "
                                 f"{r.gate_rejected_pct}%", s.shape[1]), s])
        cv2.imwrite(str(out / "sheets" / f"{r.video.replace('/', '__')}.jpg"), s)
    pd.set_option("display.width", 200)
    print(df.drop(columns="exclude_reason").to_string(index=False))
    print(f"\nworst {a.worst} included -> {out / 'sheets'}")


if __name__ == "__main__":
    main()
