"""Per-clip input checks on v2 skeletons with pose[0] (CPU; no model, no test labels used).

1. "Unusable input" (close-up) rule, a FLAG only - clips are never dropped:
   unusable = hips off-screen in > --hips-off % of the frames with a pose
              AND > --no-pose % of all frames without a pose.
   (hip off-screen = either hip outside the image by more than the gate's frame margin)
2. Front / back split of the automatic camera_view hint "front_or_back":
   face_vis  = median over posed frames of the mean visibility of nose + both eyes
   lr_front  = share of posed frames where the left shoulder (11) is to the right of
               the right shoulder (12) in the image (true for a person facing the camera)
   front if lr_front >= 0.7; back if lr_front <= 0.3; otherwise uncertain. Clips with
   another hint keep it. face_vis is reported but NOT used: MediaPipe gives face
   visibility ~1.0 even for clips filmed from behind (median 1.00, min 0.81 over the
   front_or_back clips; 2026-10-28). For spot-checking only: subjects.csv is not changed.

Writes <out>/input_checks.csv and contact sheets <out>/view_sheets/<label>_<page>.jpg
(one mid-clip frame per front_or_back clip, local only).

  python scripts/clip_input_checks.py --out results/stage_1b_class_subset/input_checks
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

NOSE, L_EYE, R_EYE, L_SH, R_SH, L_HIP, R_HIP = 0, 2, 5, 11, 12, 23, 24


def checks(g, margin, hips_off, no_pose):
    p, img, vis = g["present"], g["img"], g["vis"]
    T = len(p)
    out = {"frames": T, "no_pose_pct": round(100 * (~p).mean(), 1)}
    if p.any():
        hx = img[p][:, [L_HIP, R_HIP]]
        off = ((hx < -margin) | (hx > 1 + margin)).any(axis=(1, 2))
        out["hips_offscreen_pct"] = round(100 * off.mean(), 1)
        out["face_vis"] = round(float(np.median(vis[p][:, [NOSE, L_EYE, R_EYE]].mean(1))), 3)
        out["lr_front"] = round(float((img[p, L_SH, 0] > img[p, R_SH, 0]).mean()), 3)
    else:
        out.update(hips_offscreen_pct=np.nan, face_vis=np.nan, lr_front=np.nan)
    out["unusable_input"] = bool(out["no_pose_pct"] > no_pose and
                                 (out["hips_offscreen_pct"] > hips_off
                                  if p.any() else True))
    return out


def view_label(hint, face_vis, lr_front):
    if hint != "front_or_back":
        return hint
    if not np.isfinite(lr_front):
        return "uncertain"
    if lr_front >= 0.7:
        return "front"
    if lr_front <= 0.3:
        return "back"
    return "uncertain"


def thumb(frames_root, name, label):
    files = sorted((frames_root / name).glob("frame_*.jpg"))
    im = None
    for f in files[len(files) // 2:] + files[:len(files) // 2][::-1]:
        im = cv2.imread(str(f))
        if im is not None:
            break
    if im is None:
        im = np.zeros((90, 160, 3), np.uint8)
    im = cv2.resize(im, (160, int(160 * im.shape[0] / im.shape[1])))[:120]
    im = np.pad(im, ((0, 120 - im.shape[0]), (0, 0), (0, 0)))
    cv2.rectangle(im, (0, 0), (160, 14), (0, 0, 0), -1)
    cv2.putText(im, f"{name.split('/')[1]} {label}"[:30], (2, 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/stage_1b_class_subset/split/manifest.csv")
    ap.add_argument("--split", default="results/stage_1b_class_subset/split/split.json")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--hips-off", type=float, default=80.0)
    ap.add_argument("--no-pose", type=float, default=40.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    (out / "view_sheets").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str}).fillna(
        {"camera_view": ""}).set_index("name")
    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    names = sorted(set(split["test"]) | {n for f in split["folds"] for n in f["val"]})
    test = set(split["test"])
    cfg = QualityConfig()
    rows = []
    for i, n in enumerate(names):
        g = gate_clip(REPO / a.skeletons / n, cfg, selection="pose0")
        r = {"name": n, "class": man.loc[n, "class"], "subject_id": man.loc[n, "subject_id"],
             "set": "test" if n in test else "dev", "camera_view_hint": man.loc[n, "camera_view"]}
        r.update(checks(g, cfg.frame_margin, a.hips_off, a.no_pose))
        r["view_front_back"] = view_label(r["camera_view_hint"], r["face_vis"], r["lr_front"])
        rows.append(r)
        if i % 50 == 0:
            print(f"  {i + 1}/{len(names)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "input_checks.csv", index=False, encoding="utf-8")
    (out / "rule.json").write_text(json.dumps({
        "unusable_input": f"hips off-screen > {a.hips_off}% of posed frames AND no-pose > "
                          f"{a.no_pose}% of frames", "hip_margin": cfg.frame_margin,
        "front_back": "front: lr_front >= 0.7; back: lr_front <= 0.3; else uncertain "
                      "(only for hint front_or_back); face_vis not used (always ~1)"},
        indent=2),
        encoding="utf-8")

    fb = df[df["camera_view_hint"] == "front_or_back"]
    fr = REPO / a.frames
    for lab in ("back", "uncertain", "front"):
        sel = fb[fb["view_front_back"] == lab]["name"].tolist()
        for pg in range(0, len(sel), 48):
            tiles = [thumb(fr, n, lab) for n in sel[pg:pg + 48]]
            while len(tiles) % 8:
                tiles.append(np.zeros_like(tiles[0]))
            s = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
            cv2.imwrite(str(out / "view_sheets" / f"{lab}_{pg // 48 + 1}.jpg"), s)
    pd.set_option("display.width", 200)
    print(f"\n{len(df)} clips (dev + test; test labels not used)")
    print("unusable_input:", int(df["unusable_input"].sum()),
          df.loc[df["unusable_input"], ["name", "set", "no_pose_pct", "hips_offscreen_pct"]]
          .to_string(index=False))
    print("\nview split of 'front_or_back':\n" + fb["view_front_back"].value_counts().to_string())
    print("\nper class:\n" + pd.crosstab(df["class"], df["view_front_back"]).to_string())


if __name__ == "__main__":
    main()
