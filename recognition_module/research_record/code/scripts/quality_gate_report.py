"""Run the Stage 3 quality gate + person selection over a skeleton tree and
report how many detected frames are implausible (UTF-8 CSV/JSON + overlays).

Overlays: for the chosen classes, a deterministic sample of REJECTED frames
(labelled with the reasons) and ACCEPTED frames, drawn on the original image,
so a person can judge whether the gate is right.

  python scripts/quality_gate_report.py --skeletons data/processed/skeletons_v2 \
      --out-dir results/stage_0b_v2/quality_gate
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip  # noqa: E402

CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]
OVERLAY_CLASSES = ["bench_press", "incline_bench_press", "decline_bench_press",
                   "lat_pulldown", "barbell_biceps_curl", "romanian_deadlift"]


def draw(img, xy, color):
    h, w = img.shape[:2]
    P = [(int(x * w), int(y * h)) for x, y in xy]
    for a, b in CONN:
        cv2.line(img, P[a], P[b], color, 2)
    for i in range(11, 29):
        cv2.circle(img, P[i], 3, (0, 0, 255), -1)


def tile(frames_root, name, t, xy, label, color):
    files = sorted((frames_root / name).glob("frame_*.jpg"))
    im = cv2.imread(str(files[t]))
    s = 320 / im.shape[1]
    im = cv2.resize(im, None, fx=s, fy=s)
    draw(im, xy, color)
    cv2.rectangle(im, (0, 0), (im.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(im, f"{name.split('/')[1]} f{t} {label}"[:60], (3, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return im


def sheet(tiles, cols=3):
    if not tiles:
        return None
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 320 - t.shape[1]), (0, 0))) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--out-dir", default="results/stage_0b_v2/quality_gate")
    ap.add_argument("--n-rejected", type=int, default=9)
    ap.add_argument("--n-accepted", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selection", choices=["pose0", "tracks"], default="tracks")
    a = ap.parse_args()
    sk, fr, out = REPO / a.skeletons, REPO / a.frames, REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cfg = QualityConfig()
    rng = np.random.default_rng(a.seed)

    rows, pools = [], {c: {"rej": [], "acc": []} for c in OVERLAY_CLASSES}
    classes = sorted(p.name for p in sk.iterdir() if p.is_dir())
    for ci, cls in enumerate(classes):
        for vd in sorted(p for p in (sk / cls).iterdir() if p.is_dir()):
            name = f"{cls}/{vd.name}"
            g = gate_clip(vd, cfg, selection=a.selection)
            p, ok = g["present"], g["ok"]
            any_pose = g["n_candidates"] > 0
            row = {"class": cls, "video": vd.name, "frames": len(p),
                   "any_pose": int(any_pose.sum()), "detected": int(p.sum()),
                   "dropped_by_selection": int((any_pose & ~p).sum()),
                   "accepted": int(ok.sum()), "rejected": int((p & ~ok).sum()),
                   "person_switched_from_pose0": int((g["choice"] > 0).sum()),
                   "n_tracks": g["selection_info"].get("n_tracks", "")}
            row.update({f"rej_{k}": int(v.sum()) for k, v in g["reasons"].items()})
            rows.append(row)
            if cls in pools:
                for t in np.where(p & ~ok)[0]:
                    why = "+".join(k for k, v in g["reasons"].items() if v[t])
                    pools[cls]["rej"].append((name, int(t), g["img"][t], why))
                for t in np.where(ok)[0][::25]:
                    pools[cls]["acc"].append((name, int(t), g["img"][t], "accepted"))
        print(f"  class {ci + 1}/{len(classes)} {cls}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "quality_gate_per_clip.csv", index=False, encoding="utf-8")
    rej_cols = [c for c in df.columns if c.startswith("rej_")]
    per = df.groupby("class")[["frames", "any_pose", "detected", "dropped_by_selection",
                               "accepted", "rejected", "person_switched_from_pose0"]
                              + rej_cols].sum()
    per.loc["TOTAL"] = per.sum()
    per["detected_pct"] = (100 * per.detected / per.frames).round(2)
    per["accepted_pct_of_frames"] = (100 * per.accepted / per.frames).round(2)
    per["rejected_pct_of_detected"] = (100 * per.rejected / per.detected.clip(lower=1)).round(2)
    per.to_csv(out / "quality_gate_per_class.csv", encoding="utf-8")
    (out / "quality_config.json").write_text(json.dumps(cfg.__dict__, indent=2),
                                             encoding="utf-8")

    for cls, pool in pools.items():
        tiles = []
        for kind, n, color in (("rej", a.n_rejected, (0, 165, 255)), ("acc", a.n_accepted,
                                                                      (0, 255, 0))):
            items = pool[kind]
            if items:
                pick = rng.choice(len(items), min(n, len(items)), replace=False)
                tiles += [tile(fr, items[i][0], items[i][1], items[i][2], items[i][3], color)
                          for i in sorted(pick)]
        s = sheet(tiles)
        if s is not None:
            cv2.imwrite(str(out / f"gate_{cls}.jpg"), s)
    pd.set_option("display.width", 220)
    print(per[["frames", "any_pose", "dropped_by_selection", "detected_pct",
               "accepted_pct_of_frames", "rejected", "rejected_pct_of_detected",
               "person_switched_from_pose0"] + rej_cols].to_string())


if __name__ == "__main__":
    main()
