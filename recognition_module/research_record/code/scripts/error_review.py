"""E0: review the misclassified validation clips of a cross-validated run (CPU only;
the test set is not read).

For every wrong clip (predictions_val_<checkpoint>.csv of each fold) writes one row
to errors.csv: fold, clip, true/pred class, subject, camera_view, % no-pose frames,
% gate-rejected (of detected), % frames with hips off-screen (upper-body framing),
median shoulder width (fraction of image width; large = close-up), % multi-person
frames, manifest flags (split_screen etc.), how many val clips of that subject and
class the fold had and how many of them were wrong, and how many train clips /
subjects the true class had in that fold.

Overlay sheet per wrong clip: 8 evenly spaced frames with the pose[0] skeleton
(green accepted by the gate, orange rejected, "no pose" when missing), plus 4
frames of a correctly classified val clip of the PREDICTED class for comparison.

  python scripts/error_review.py --runs "workdir/research/baseline_v2_pose0_nogate_f{fold}_run2" \
      --out results/stage_2_baseline_10cls/error_review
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
L_SH, R_SH = 11, 12
W = 320


def frame_tile(frames_root, name, t, xy, ok, label):
    files = sorted((frames_root / name).glob("frame_*.jpg"))
    im = None
    for d in range(len(files)):              # nearest readable frame
        for tt in (t - d, t + d):
            if 0 <= tt < len(files):
                im = cv2.imread(str(files[tt]))
                if im is not None:
                    t = tt
                    break
        if im is not None:
            break
    if im is None:
        return np.zeros((180, W, 3), np.uint8)
    s = W / im.shape[1]
    im = cv2.resize(im, None, fx=s, fy=s)
    h, w = im.shape[:2]
    if np.isfinite(xy).all():
        color = (0, 255, 0) if ok else (0, 165, 255)
        P = [(int(x * w), int(y * h)) for x, y in xy]
        for a, b in CONN:
            cv2.line(im, P[a], P[b], color, 2)
        for i in range(11, 29):
            cv2.circle(im, P[i], 3, (0, 0, 255), -1)
        tag = "ok" if ok else "rejected"
    else:
        tag = "no pose"
    cv2.rectangle(im, (0, 0), (w, 18), (0, 0, 0), -1)
    cv2.putText(im, f"{label} f{t} {tag}"[:58], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (255, 255, 255), 1)
    return im


def grid(tiles, cols=4):
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, W - t.shape[1]), (0, 0))) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def banner(text, width):
    b = np.zeros((26, width, 3), np.uint8)
    cv2.putText(b, text[:140], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="run dir pattern with {fold}")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--checkpoint", default="last", choices=["last", "best"])
    ap.add_argument("--manifest", default="results/stage_1b_class_subset/split/manifest.csv")
    ap.add_argument("--split", default="results/stage_1b_class_subset/split/split.json")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str}).fillna(
        {"flags": "", "camera_view": ""}).set_index("name")
    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    cfg, fr, sk = QualityConfig(), REPO / a.frames, REPO / a.skeletons
    gates = {}

    def gate(name):
        if name not in gates:
            gates[name] = gate_clip(sk / name, cfg, selection="pose0")
        return gates[name]

    rows = []
    for k in a.folds:
        p = pd.read_csv(REPO / a.runs.format(fold=k) / f"predictions_val_{a.checkpoint}.csv")
        p["subject"] = [man.loc[c, "subject_id"] for c in p["clip"]]
        train = man.loc[split["folds"][k]["train"]]
        for r in p[p["true"] != p["pred"]].itertuples():
            g = gate(r.clip)
            pres, ok = g["present"], g["ok"]
            img = g["img"]
            sw = np.abs(img[pres, R_SH, 0] - img[pres, L_SH, 0])
            same = p[(p["subject"] == r.subject) & (p["true"] == r.true)]
            tr = train[train["class"] == r.true]
            m = man.loc[r.clip]
            rows.append({
                "fold": k, "clip": r.clip, "true": r.true, "pred": r.pred,
                "subject_id": r.subject, "camera_view": m["camera_view"],
                "frames": len(pres), "no_pose_pct": round(100 * (~pres).mean(), 1),
                "gate_rejected_pct": round(100 * (pres & ~ok).sum() / max(pres.sum(), 1), 1),
                "hips_offscreen_pct": round(100 * g["lower_masked"][pres].mean(), 1)
                if pres.any() else np.nan,
                "median_shoulder_width": round(float(np.median(sw)), 3) if len(sw) else np.nan,
                "multi_person_pct": round(100 * float(m["multi_person"]) / max(len(pres), 1), 1),
                "flags": m["flags"],
                "subject_val_clips_this_class": len(same),
                "subject_val_clips_wrong": int((same["true"] != same["pred"]).sum()),
                "train_clips_true_class": len(tr),
                "train_subjects_true_class": tr["subject_id"].nunique(),
            })
            # overlay sheet
            T = len(pres)
            ts = np.linspace(0, T - 1, 8).round().astype(int)
            tiles = [frame_tile(fr, r.clip, t, img[t, :33], ok[t], f"TRUE {r.true}") for t in ts]
            ref = p[(p["true"] == r.pred) & (p["pred"] == r.pred)]
            if len(ref):
                rc = ref["clip"].iloc[0]
                gr = gate(rc)
                tr_ = np.linspace(0, len(gr["present"]) - 1, 4).round().astype(int)
                tiles += [frame_tile(fr, rc, t, gr["img"][t, :33], gr["ok"][t],
                                     f"ref {r.pred}") for t in tr_]
            s = grid(tiles)
            s = np.vstack([banner(f"fold {k}: {r.clip}  true={r.true}  pred={r.pred}  "
                                  f"subject={r.subject}  view={m['camera_view']}  "
                                  f"(row 3 = correctly classified {r.pred} clip)", s.shape[1]), s])
            cv2.imwrite(str(out / "sheets" / f"f{k}_{r.clip.replace('/', '__')}.jpg"), s)
    df = pd.DataFrame(rows)
    df.to_csv(out / "errors.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.drop(columns=["frames"]).to_string(index=False))
    print(f"\n{len(df)} wrong clips -> {out / 'errors.csv'}; sheets in {out / 'sheets'}")


if __name__ == "__main__":
    main()
