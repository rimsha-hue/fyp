"""Draft subject-group suggestions to speed up manual subject labelling.

SUGGESTIONS ONLY: the human makes the final decision on every subject_id.

Per video, 6 frames (evenly spaced over frames with a v2 pose):
  person descriptor = ImageNet ResNet-50 features of the person crop
                      (v2 primary_bbox, +20% margin)          -> body, clothes
  scene descriptor  = ResNet-50 features of the full frame    -> gym, set, overlays/watermarks
Video descriptor = mean over frames; similarity = mean of the two cosine
similarities. Groups = agglomerative clustering (average linkage) at a fixed
similarity threshold. No face model is used (faces are often hidden), so
groups tend to merge videos from one gym/channel; that errs on the safe side
for a subject split (merging is strict, splitting one person causes leakage).

Confidence per video: margin between similarity to its own group and to the
nearest other group; singletons and small margins are listed as low confidence.

Outputs:
  data/metadata/subjects_suggestions.csv           (never touches subjects.csv)
  results/stage_1_subjects/low_confidence.csv
  results/stage_1_subjects/group_sheets/G###.jpg   (one thumbnail per video)
  data/processed/cache_research/video_embeddings.npz (cache, git-ignored)

  python scripts/suggest_subject_groups.py
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(rgb: np.ndarray) -> np.ndarray:
    """Pad to square, resize to 224, ImageNet-normalise -> (3,224,224)."""
    h, w = rgb.shape[:2]
    s = max(h, w)
    pad = np.zeros((s, s, 3), np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = rgb
    x = cv2.resize(pad, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def pick_frames(skel_dir: Path, n: int):
    """Indices + primary bbox of n evenly spaced frames that have a pose."""
    files = sorted(skel_dir.glob("frame_*.json"))
    have = []
    for i, f in enumerate(files):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("has_pose") and d.get("primary_bbox"):
            have.append((i, d["primary_bbox"]))
    if not have:
        idx = np.linspace(0, len(files) - 1, min(n, len(files))).round().astype(int)
        return [(int(i), None) for i in idx]
    sel = np.linspace(0, len(have) - 1, min(n, len(have))).round().astype(int)
    return [have[i] for i in sel]


def crop(rgb, bbox, margin=0.2):
    h, w = rgb.shape[:2]
    if bbox is None:
        return rgb
    x0, x1 = max(bbox["xmin"], 0.0), min(bbox["xmax"], 1.0)
    y0, y1 = max(bbox["ymin"], 0.0), min(bbox["ymax"], 1.0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    X0, X1 = int(max(x0 - mx, 0) * w), int(min(x1 + mx, 1) * w)
    Y0, Y1 = int(max(y0 - my, 0) * h), int(min(y1 + my, 1) * h)
    return rgb[Y0:Y1, X0:X1] if X1 - X0 > 8 and Y1 - Y0 > 8 else rgb


@torch.no_grad()
def embed_all(names, sk, fr, n_frames, log=print):
    from torchvision.models import ResNet50_Weights, resnet50
    net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Identity()
    net.eval()
    person, scene, thumb_frame = [], [], []
    for vi, name in enumerate(names):
        frames = sorted((fr / name).glob("frame_*.jpg"))
        xs_p, xs_s = [], []
        picks = pick_frames(sk / name, n_frames)
        thumb_frame.append(picks[len(picks) // 2][0])
        for t, bbox in picks:
            bgr = cv2.imread(str(frames[t]))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            xs_p.append(to_tensor(crop(rgb, bbox)))
            xs_s.append(to_tensor(rgb))
        f = net(torch.from_numpy(np.stack(xs_p + xs_s))).numpy()
        k = len(xs_p)
        person.append(f[:k].mean(0))
        scene.append(f[k:].mean(0))
        if (vi + 1) % 50 == 0:
            log(f"  embedded {vi + 1}/{len(names)} videos", flush=True)
    return np.stack(person), np.stack(scene), np.array(thumb_frame)


def thumbnail(fr: Path, name: str, t: int):
    """Frame t of the video, 160 px wide."""
    bgr = cv2.imread(str(sorted((fr / name).glob("frame_*.jpg"))[int(t)]))
    return cv2.resize(bgr, (160, int(160 * bgr.shape[0] / bgr.shape[1])))


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--template", default="data/metadata/subjects_template.csv")
    ap.add_argument("--out-csv", default="data/metadata/subjects_suggestions.csv")
    ap.add_argument("--out-dir", default="results/stage_1_subjects")
    ap.add_argument("--cache", default="data/processed/cache_research/video_embeddings.npz")
    ap.add_argument("--frames-per-video", type=int, default=6)
    ap.add_argument("--sim-threshold", type=float, default=0.80,
                    help="average-linkage similarity needed to join a group")
    ap.add_argument("--low-margin", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-sheets", action="store_true", help="skip the group contact sheets")
    ap.add_argument("--merge-low", type=float, default=0.70,
                    help="list group pairs with average similarity in [merge_low, threshold)")
    ap.add_argument("--merge-sheets", type=int, default=60,
                    help="draw side-by-side sheets for the top-N merge candidates")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sk, fr, out = REPO / a.skeletons, REPO / a.frames, REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tpl = pd.read_csv(REPO / a.template, dtype=str).fillna("")
    names = [f"{c}/{v}" for c, v in zip(tpl["class"], tpl["video"]) if (fr / c / v).is_dir()]

    cache = REPO / a.cache
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        assert list(z["names"]) == names, "cache does not match the video list; delete it"
        person, scene, thumb_frame = z["person"], z["scene"], z["thumb_frame"]
    else:
        person, scene, thumb_frame = embed_all(names, sk, fr, a.frames_per_video)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, names=np.array(names), person=person, scene=scene,
                            thumb_frame=thumb_frame)
    thumb_of = dict(zip(names, thumb_frame))

    P, S = l2n(person), l2n(scene)
    sim = (P @ P.T + S @ S.T) / 2
    from sklearn.cluster import AgglomerativeClustering
    lab = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                  distance_threshold=1 - a.sim_threshold).fit_predict(1 - sim)
    # group ids ordered by size (largest first)
    order = pd.Series(lab).value_counts().index
    gid = {g: f"G{i + 1:03d}" for i, g in enumerate(order)}
    groups = np.array([gid[g] for g in lab])

    rows = []
    for i, n in enumerate(names):
        own = groups == groups[i]
        others = [g for g in set(groups) if g != groups[i]]
        own_sim = sim[i, own & (np.arange(len(names)) != i)].mean() if own.sum() > 1 else np.nan
        other_best = max(sim[i, groups == g].mean() for g in others) if others else np.nan
        nn = [j for j in np.argsort(-sim[i]) if j != i][:3]
        size = int(own.sum())
        margin = own_sim - other_best if size > 1 else np.nan
        low = size == 1 or margin < a.low_margin
        rows.append({"class": n.split("/")[0], "video": n.split("/")[1],
                     "suggested_subject_id": groups[i], "group_size": size,
                     "group_classes": len({names[j].split("/")[0] for j in np.where(own)[0]}),
                     "own_group_sim": round(float(own_sim), 3) if size > 1 else "",
                     "best_other_group_sim": round(float(other_best), 3),
                     "margin": round(float(margin), 3) if size > 1 else "",
                     "confidence": "low" if low else "ok",
                     **{f"nn{k + 1}": names[j] for k, j in enumerate(nn)},
                     **{f"nn{k + 1}_sim": round(float(sim[i, j]), 3) for k, j in enumerate(nn)}})
    df = pd.DataFrame(rows)
    df = tpl[["class", "video", "camera_view_hint"]].merge(df, on=["class", "video"], how="left")
    df.to_csv(REPO / a.out_csv, index=False, encoding="utf-8")
    low = df[df["confidence"] == "low"].sort_values(["suggested_subject_id", "class", "video"])
    low.to_csv(out / "low_confidence.csv", index=False, encoding="utf-8")

    if not a.no_sheets:
        gs = out / "group_sheets"
        gs.mkdir(parents=True, exist_ok=True)
        for old in gs.glob("G*.jpg"):
            old.unlink()
        for g in sorted(set(groups)):
            members = [n for n, x in zip(names, groups) if x == g][:30]
            tiles = []
            for n in members:
                t = thumbnail(fr, n, thumb_of[n])
                cv2.rectangle(t, (0, 0), (t.shape[1], 14), (0, 0, 0), -1)
                cv2.putText(t, n.split("/")[1][:24], (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                            (255, 255, 255), 1)
                tiles.append(t)
            h = max(t.shape[0] for t in tiles)
            tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
            while len(tiles) % 6:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
            cv2.imwrite(str(gs / f"{g}.jpg"), sheet)

    # candidate merges: pairs of groups (any classes) whose average similarity is
    # just below the joining threshold -- the same person may appear in several
    # exercises with different clothes/gyms; the human decides
    gl = sorted(set(groups))
    idx = {g: np.where(groups == g)[0] for g in gl}
    pairs = []
    for i, g1 in enumerate(gl):
        for g2 in gl[i + 1:]:
            s = float(sim[np.ix_(idx[g1], idx[g2])].mean())
            if a.merge_low <= s < a.sim_threshold:
                c1 = sorted({names[j].split("/")[0] for j in idx[g1]})
                c2 = sorted({names[j].split("/")[0] for j in idx[g2]})
                pairs.append({"group_a": g1, "group_b": g2, "avg_sim": round(s, 3),
                              "classes_a": ";".join(c1), "classes_b": ";".join(c2),
                              "different_classes": set(c1) != set(c2),
                              "videos_a": ";".join(names[j].split("/")[1] for j in idx[g1]),
                              "videos_b": ";".join(names[j].split("/")[1] for j in idx[g2])})
    mc = pd.DataFrame(pairs).sort_values("avg_sim", ascending=False) if pairs else pd.DataFrame()
    mc.to_csv(out / "merge_candidates.csv", index=False, encoding="utf-8")
    if not a.no_sheets and len(mc):
        ms = out / "merge_sheets"
        ms.mkdir(parents=True, exist_ok=True)
        for old in ms.glob("*.jpg"):
            old.unlink()
        for k, (_, r) in enumerate(mc.head(a.merge_sheets).iterrows(), 1):
            rows_img = []
            for g in (r["group_a"], r["group_b"]):
                members = [names[j] for j in idx[g]][:6]
                tiles = []
                for n in members:
                    t = thumbnail(fr, n, thumb_of[n])
                    cv2.rectangle(t, (0, 0), (t.shape[1], 14), (0, 0, 0), -1)
                    cv2.putText(t, f"{g} {n.split('/')[1]}"[:28], (2, 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    tiles.append(t)
                h = max(t.shape[0] for t in tiles)
                tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
                while len(tiles) < 6:
                    tiles.append(np.zeros_like(tiles[0]))
                rows_img.append(np.hstack(tiles))
            w = max(x.shape[1] for x in rows_img)
            rows_img = [np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0))) for x in rows_img]
            cv2.imwrite(str(ms / f"M{k:03d}_{r['group_a']}_{r['group_b']}.jpg"),
                        np.vstack(rows_img))

    sizes = df["group_size"].dropna()
    summary = {"videos": len(names), "groups": int(df["suggested_subject_id"].nunique()),
               "singletons": int((sizes == 1).sum()), "largest_group": int(sizes.max()),
               "low_confidence": int(len(low)), "sim_threshold": a.sim_threshold,
               "merge_candidates": int(len(mc)),
               "merge_candidates_different_classes": int(mc["different_classes"].sum())
               if len(mc) else 0,
               "nn1_sim_quantiles": {q: round(float(np.quantile(df["nn1_sim"].dropna(), q)), 3)
                                     for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
    (out / "suggestion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
