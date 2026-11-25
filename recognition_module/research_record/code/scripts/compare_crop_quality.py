"""Crop test: old (skeletons_v2_new_v3_train) vs cropped (skeletons_v2_new_v3_crop) skeleton
quality on the 45 Instagram clips (no training; test set not read).

Metrics as in scripts/diagnose_deadlift.py quality() (primary pose, 19 body joints, frames
with a pose): jitter_rel = median over joints of mean |2nd difference| (image coords) / median
body height; lowvis_joints_pct = % joints with visibility < 0.5; body_height_frac = median
body height / frame height. Added: world_jitter_rel (same on world coords, the model input).

Rule (fixed by Rimsha 2026-11-21): "cleaner" if Instagram deadlift median jitter_rel drops by
>= 30 % AND median lowvis_joints_pct does not increase.

  python scripts/compare_crop_quality.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import load_candidates  # noqa: E402

OLD = REPO / "data/processed/skeletons_v2_new_v3_train"
NEW = REPO / "data/processed/skeletons_v2_new_v3_crop"
OUT = REPO / "results/stage_6_sgkf_split/crop_test"
BODY = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32), (0, 11), (0, 12)]


def load(root, name):
    d = root / name
    cands = load_candidates(d)
    T = len(cands)
    img = np.full((T, 33, 2), np.nan, np.float32)
    world = np.full((T, 33, 3), np.nan, np.float32)
    vis = np.zeros((T, 33), np.float32)
    for t, cs in enumerate(cands):
        if cs:
            img[t], vis[t], world[t] = cs[0]["img"], cs[0]["vis"], cs[0]["world"]
    files = sorted(d.glob("frame_*.json"))
    heads = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return {"img": img, "vis": vis, "world": world, "heads": heads,
            "W": heads[0]["width"], "H": heads[0]["height"]}


def jitter(x):
    """median over joints of mean |2nd difference| summed over coords, / median body height."""
    if len(x) < 3:
        return np.nan
    h = np.nanmedian(x[:, :, 1].max(1) - x[:, :, 1].min(1))
    acc = np.abs(np.diff(x, n=2, axis=0)).sum(-1)
    return float(np.nanmedian(acc.mean(0)) / h) if h and h > 0 else np.nan


def quality(rc):
    pres = np.isfinite(rc["img"]).all(axis=(1, 2))
    v = rc["vis"][pres][:, BODY]
    img = rc["img"][pres][:, BODY]
    wld = rc["world"][pres][:, BODY]
    h = np.nanmedian(img[:, :, 1].max(1) - img[:, :, 1].min(1)) if len(img) else np.nan
    return {"frames": len(pres), "missing_frames_pct": 100 * (1 - pres.mean()),
            "lowvis_joints_pct": 100 * (v < 0.5).mean() if len(v) else 100.0,
            "lower_body_lowvis_pct": 100 * (v[:, 11:] < 0.5).mean() if len(v) else 100.0,
            "body_height_frac": h, "jitter_rel": jitter(img),
            "world_jitter_rel": jitter(wld) if np.isfinite(wld).all() else np.nan}


def draw(im, pts, vis, color):
    H, W = im.shape[:2]
    if not np.isfinite(pts).all():
        return im
    p = (pts * [W, H]).astype(int)
    for i, j in EDGES:
        if vis[i] > 0.5 and vis[j] > 0.5:
            cv2.line(im, tuple(p[i]), tuple(p[j]), color, 3)
    for k in BODY:
        cv2.circle(im, tuple(p[k]), 5, color if vis[k] > 0.5 else (160, 160, 160), -1)
    return im


def sheet(name, frames_dir, old, new, outp, rows=6, tile=300):
    """rows evenly spaced frames: old pass (red) | crop pass (green, crop box blue);
    grey dots = joint visibility < 0.5."""
    T = len(old["heads"])
    out = []
    for t in np.linspace(0, T - 1, rows).round().astype(int):
        tiles = []
        for rc, col in [(old, (0, 0, 255)), (new, (0, 200, 0))]:
            im = cv2.imread(str(REPO / frames_dir / rc["heads"][t]["frame"]))
            im = draw(im, rc["img"][t], rc["vis"][t], col)
            c = rc["heads"][t].get("crop")
            if c:
                cv2.rectangle(im, (c["x0"], c["y0"]), (c["x0"] + c["side"], c["y0"] + c["side"]),
                              (255, 0, 0), 3)
            s = tile / max(im.shape[:2])
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)))
            pad = np.zeros((tile, tile, 3), np.uint8)
            pad[:im.shape[0], :im.shape[1]] = im
            cv2.putText(pad, f"t={t} {'old' if col[2] else 'crop'}", (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            tiles.append(pad)
        out.append(np.hstack(tiles))
    head = np.full((34, out[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, name[:70], (5, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(outp), np.vstack([head] + out), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    man = pd.read_csv(REPO / "results/stage_6_sgkf_split/manifest_dev_v3.csv").drop_duplicates("name")
    ig = man[man.source == "instagram_v3"].set_index("name")
    assert len(ig) == 45
    fd = pd.read_csv(REPO / "results/stage_4_new_data_v3/extra_train_manifest_v3.csv").set_index("name")["frames_dir"]
    rows, data = [], {}
    for n in sorted(ig.index):
        old, new = load(OLD, n), load(NEW, n)
        assert len(old["heads"]) == len(new["heads"]), n
        data[n] = (old, new)
        qo, qn = quality(old), quality(new)
        r = {"clip": n, "class": ig.loc[n, "class"], "frames": qo["frames"]}
        for k in ["missing_frames_pct", "lowvis_joints_pct", "lower_body_lowvis_pct",
                  "body_height_frac", "jitter_rel", "world_jitter_rel"]:
            r[f"{k}_old"], r[f"{k}_new"] = qo[k], qn[k]
        rows.append(r)
    q = pd.DataFrame(rows)
    q.round(4).to_csv(OUT / "quality_by_clip_old_vs_new.csv", index=False)

    # sanity: old metrics must equal the diagnosis numbers for the same clips
    diag = pd.read_csv(REPO / "results/stage_6_sgkf_split/deadlift_diag/quality_by_clip.csv").set_index("clip")
    for k in ["lowvis_joints_pct", "body_height_frac", "jitter_rel"]:
        d = np.nanmax(np.abs(q[f"{k}_old"].values - diag.loc[q["clip"], k].values))
        assert d < 1e-3, (k, d)

    cols = ["lowvis_joints_pct", "lower_body_lowvis_pct", "body_height_frac", "jitter_rel",
            "world_jitter_rel", "missing_frames_pct"]
    agg = {f"{c}_{s}": (f"{c}_{s}", "median") for c in cols for s in ("old", "new")}
    g = q.groupby("class").agg(clips=("clip", "size"), **agg)
    g.loc["all_instagram"] = [len(q)] + [q[f"{c}_{s}"].median() for c in cols for s in ("old", "new")]
    g.round(4).to_csv(OUT / "quality_by_class_old_vs_new.csv")
    print("median per clip, old -> new:")
    for cls, r in g.iterrows():
        print(f"  {cls:15s} ({int(r.clips):2d}) " + "  ".join(
            f"{c} {r[f'{c}_old']:.4g}->{r[f'{c}_new']:.4g}" for c in cols))

    dl = g.loc["deadlift"]
    drop = 1 - dl.jitter_rel_new / dl.jitter_rel_old
    ok_j = drop >= 0.30
    ok_v = dl.lowvis_joints_pct_new <= dl.lowvis_joints_pct_old
    rule = {"instagram_deadlift_clips": int(dl.clips),
            "median_jitter_old": round(dl.jitter_rel_old, 4), "median_jitter_new": round(dl.jitter_rel_new, 4),
            "jitter_drop_pct": round(100 * drop, 1), "jitter_ok": bool(ok_j),
            "median_lowvis_old": round(dl.lowvis_joints_pct_old, 2),
            "median_lowvis_new": round(dl.lowvis_joints_pct_new, 2), "lowvis_ok": bool(ok_v),
            "cleaner": bool(ok_j and ok_v)}
    (OUT / "rule.json").write_text(json.dumps(rule, indent=2), encoding="utf-8")
    print("\nRULE:", rule)

    sq = q[q["class"] == "squat"].sort_values("jitter_rel_old", ascending=False)["clip"].head(3).tolist()
    picks = [n for n in q["clip"] if "deadlift_05_" in n or "deadlift_11_" in n] + sq
    for n in picks:
        sheet(n, fd[n], *data[n], OUT / "sheets" / (n.replace("/", "__") + ".jpg"))
    print("sheets:", picks, "(squats = 3 highest old jitter)")


if __name__ == "__main__":
    main()
