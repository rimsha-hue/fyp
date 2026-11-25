"""Diagnose one val confusion of an experiment arm (CPU, no training; test set not read).

For every val clip of class --true predicted as --pred by arm B (from compare_arms.py's
predictions_val_last_all.csv):
  1. nearest TRAINING windows of that run (its own train fold + extra clips, the
     run's last.pt): (a) model space = pooled EfficientGCN feature, cosine distance;
     (b) model-free pose space = per-window mean / std of the normalised joints and
     mean |velocity| (z-scored on the train windows), Euclidean. Train windows are
     taken unmirrored AND mirrored (training mirrors with p = 0.5).
     Also the clip's softmax P(true) / P(pred) under arm A's and arm B's last.pt.
  2. overlay sheets (pose[0] skeleton): every extra clip of class --pred, the wrong
     val clips, and the nearest Kaggle --pred train clips; plus simple per-clip
     pose stats (torso angle from vertical, wrist vs shoulder vertical motion,
     no-pose %) for those clips and the class means.
  3. training windows per class per fold, without / with the extra clips.

  python scripts/diagnose_confusion.py --true deadlift --pred tricep_dips \
      --out results/stage_4_new_data/diagnose_deadlift_dips
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import model as models  # noqa: E402
from src.research.dataset_v2 import DataConfig, WindowDataset, load_or_build  # noqa: E402
from src.research.preprocess import PreprocessConfig  # noqa: E402
from src.research.quality import QualityConfig, gate_clip  # noqa: E402
from src.research.skeleton_layout import body_graph  # noqa: E402
from src.research.split import classes_from_split, select_extra_train  # noqa: E402
from src.research.windows import window_starts  # noqa: E402

spec = importlib.util.spec_from_file_location("er", REPO / "scripts/error_review.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)
torch.set_grad_enabled(False)


def setup(run_dir):
    """Rebuild data + model of a finished run exactly as train_research.py did
    (train windows deterministic: no mirroring / augmentation here)."""
    rc = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    a = rc["args"]
    assert not a["evaluate_test"]
    man = pd.read_csv(REPO / a["manifest"], dtype={"subject_id": str}).fillna({"subject_id": ""})
    split = json.loads((REPO / a["split"]).read_text(encoding="utf-8"))
    classes = classes_from_split(man, split)
    labels = {n: classes.index(c) for n, c in zip(man.name, man["class"]) if c in classes}
    subj = dict(zip(man.name, man.subject_id))
    fps = dict(zip(man.name, man["effective_fps"]))
    fold = split["folds"][a["fold"]]
    pre = PreprocessConfig(include_hands=a["hands"], smoothing=a["smoothing"],
                           max_gap=a["max_gap"], target_fps=a["fps"])
    dcfg = DataConfig(a["skeletons_root"], a["source"], a["quality_gate"], a["selection"], pre)
    clips = load_or_build(fold["train"] + fold["val"], fps, dcfg, REPO,
                          REPO / a["cache_root"], log=lambda *_: None)
    extra = []
    if a["extra_train"]:
        ex = pd.read_csv(REPO / a["extra_train"], dtype={"subject_id": str})
        extra, _ = select_extra_train(ex, split, a["fold"], subj)
        assert sorted(extra) == sorted(rc["extra_train_clips"])
        labels.update({n: classes.index(c) for n, c in zip(ex["name"], ex["class"])})
        subj.update(dict(zip(ex["name"], ex["subject_id"])))
        fps.update(dict(zip(ex["name"], ex["effective_fps"])))
        dx = DataConfig(a["extra_skeletons_root"], a["source"], a["quality_gate"],
                        a["selection"], pre)
        clips.update(load_or_build(extra, fps, dx, REPO, REPO / a["cache_root"],
                                   log=lambda *_: None))
    g = body_graph(include_head=True, include_hands=a["hands"])
    cfg = yaml.safe_load(open(REPO / a["config"], encoding="utf-8"))
    net = models.create(cfg["model_type"], **cfg["model_args"],
                        data_shape=[3, 4, a["win"], g.num_node, 1], num_class=len(classes),
                        A=torch.Tensor(g.A), parts=g.parts)
    net.load_state_dict(torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False))
    net.eval()
    common = dict(clips=clips, labels=labels, layout=g.layout, win=a["win"], stride=a["stride"])
    return dict(a=a, rc=rc, classes=classes, labels=labels, subj=subj, fold=fold, extra=extra,
                clips=clips, common=common, net=net, man=man)


def embed(net, ds, batch=128):
    """Pooled feature (L2-normalised), logits, raw model-free descriptor per window."""
    feats, logits, desc = [], [], []
    for i in range(0, len(ds), batch):
        x = torch.stack([ds[j][0] for j in range(i, min(i + batch, len(ds)))]).float()
        lo, f = net(x)
        feats.append(torch.nn.functional.normalize(f.mean(dim=(2, 3, 4)), dim=1).numpy())
        logits.append(lo.numpy())
        xj = x[:, 0, :3, :, :, 0].numpy()            # joints (N, 3, T, V)
        m = x[:, 0, 3, :, :, 0].numpy()[:, None]     # joint mask (N, 1, T, V)
        xv = np.abs(x[:, 1, :3, :, :, 0].numpy())
        n = np.maximum(m.sum(2), 1)
        mu = (xj * m).sum(2) / n
        sd = np.sqrt((((xj - mu[:, :, None]) ** 2) * m).sum(2) / n)
        vel = (xv * m).sum(2) / n
        desc.append(np.concatenate([mu.reshape(len(x), -1), sd.reshape(len(x), -1),
                                    vel.reshape(len(x), -1)], 1))
    return np.concatenate(feats), np.concatenate(logits), np.concatenate(desc)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def nearest(run, wrong, k, tr_cache):
    """Rows: per wrong clip window, the k nearest train windows in both spaces."""
    key = run["a"]["out"]
    if key not in tr_cache:
        names = run["fold"]["train"] + run["extra"]
        tr0 = WindowDataset(names=names, max_windows=run["a"]["max_windows"], train=False,
                            **run["common"])
        tr1 = WindowDataset(names=names, max_windows=run["a"]["max_windows"], train=True,
                            mirror_p=1.0, **run["common"])         # always mirrored
        e0, d0, e1, d1 = *embed(run["net"], tr0)[::2], *embed(run["net"], tr1)[::2]
        emb, desc = np.vstack([e0, e1]), np.vstack([d0, d1])
        clip = np.array([tr0.names[c] for c in tr0.clip_of_item] * 2)
        mir = np.r_[np.zeros(len(tr0), bool), np.ones(len(tr0), bool)]
        mu, sd = desc.mean(0), desc.std(0) + 1e-6
        tr_cache[key] = (emb, (desc - mu) / sd, clip, mir, mu, sd)
    emb, desc, clip, mir, mu, sd = tr_cache[key]
    va = WindowDataset(names=wrong, max_windows=None, train=False, **run["common"])
    ve, vl, vd = embed(run["net"], va)
    vd = (vd - mu) / sd
    rows = []
    for w in range(len(va)):
        dm = 1 - emb @ ve[w]
        dp = np.linalg.norm(desc - vd[w], axis=1)
        for space, d in (("model", dm), ("pose", dp)):
            for r, i in enumerate(np.argsort(d)[:k]):
                rows.append({"clip": va.names[va.clip_of_item[w]], "window": w,
                             "window_pred": run["classes"][int(vl[w].argmax())],
                             "space": space, "rank": r + 1, "train_clip": clip[i],
                             "train_class": run["classes"][run["labels"][clip[i]]],
                             "train_subject": run["subj"][clip[i]],
                             "train_is_new": clip[i] in run["extra"],
                             "mirrored": bool(mir[i]), "dist": round(float(d[i]), 4)})
    # per train clip: min distance from any window of the wrong clip
    per_clip = []
    for c in sorted(set(va.names)):
        ws = [w for w in range(len(va)) if va.names[va.clip_of_item[w]] == c]
        for space, M in (("model", 1 - emb @ ve[ws].T), ("pose", np.linalg.norm(
                desc[:, None] - vd[ws][None], axis=2))):
            md = pd.Series(M.min(1)).groupby(clip).min()
            for tc, v in md.items():
                per_clip.append({"clip": c, "space": space, "train_clip": tc,
                                 "train_class": run["classes"][run["labels"][tc]],
                                 "train_is_new": tc in run["extra"], "min_dist": float(v)})
    return rows, per_clip


def clip_probs(run, names):
    va = WindowDataset(names=names, max_windows=None, train=False, **run["common"])
    _, lo, _ = embed(run["net"], va)
    out = {}
    for c in sorted(set(va.clip_of_item)):
        out[va.names[c]] = softmax(lo[va.clip_of_item == c].mean(0))
    return out


def pose_stats(skel_dir):
    """Per clip (pose[0], image coords): no-pose %, median torso angle from vertical
    (deg; 0 = upright), wrist / shoulder vertical motion ratio (std of y; dips ~ hands
    still, body moves; deadlift ~ hands move with the body), hips below knees %."""
    g = gate_clip(skel_dir, QualityConfig(), selection="pose0")
    p, img = g["present"], g["img"][:, :33]
    if p.sum() < 5:
        return {"no_pose_pct": round(100 * (~p).mean(), 1)}, g
    q = img[p]
    sh, hp = q[:, [11, 12]].mean(1), q[:, [23, 24]].mean(1)
    wr, kn = q[:, [15, 16]].mean(1), q[:, [25, 26]].mean(1)
    v = sh - hp
    ang = np.degrees(np.arctan2(np.abs(v[:, 0]), np.abs(v[:, 1]) + 1e-9))
    return {"no_pose_pct": round(100 * (~p).mean(), 1),
            "torso_angle_med": round(float(np.median(ang)), 1),
            "wrist_shoulder_motion": round(float(wr[:, 1].std() / (sh[:, 1].std() + 1e-6)), 2),
            "hips_below_knees_pct": round(100 * float((hp[:, 1] > kn[:, 1]).mean()), 1)}, g


def sheet_row(frames_dir, offset, g, label, n=6, h=200):
    p = g["present"]
    ts = np.linspace(0, len(p) - 1, n).round().astype(int)
    tiles = []
    for t in ts:
        tl = er.frame_tile(frames_dir.parent, frames_dir.name, offset + t, g["img"][t, :33],
                           g["ok"][t], label)
        s = h / tl.shape[0]
        tl = cv2.resize(tl, None, fx=s, fy=s)[:, :er.W]
        tiles.append(np.pad(tl, ((0, 0), (0, er.W - tl.shape[1]), (0, 0))))
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--true", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--preds", default="results/stage_4_new_data/experiment/"
                                       "predictions_val_last_all.csv")
    ap.add_argument("--a", default="workdir/research/s4_base_s{seed}_f{fold}")
    ap.add_argument("--b", default="workdir/research/s4_extra_s{seed}_f{fold}")
    ap.add_argument("--extra", default="results/stage_4_new_data/extra_train_manifest.csv")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    pr = pd.read_csv(REPO / a.preds)
    err = pr[(pr.arm == "B") & (pr.true == a.true) & (pr.pred == a.pred)]
    print(f"{len(err)} {a.true} -> {a.pred} errors (arm B):\n{err.to_string(index=False)}")

    # 1. nearest neighbours + probabilities
    nn_rows, pc_rows, summ, tr_cache = [], [], [], {}
    for (f, s), grp in err.groupby(["fold", "seed"]):
        wrong = sorted(grp["clip"])
        rb = setup(REPO / a.b.format(seed=s, fold=f))
        ra = setup(REPO / a.a.format(seed=s, fold=f))
        pb, pa = clip_probs(rb, wrong), clip_probs(ra, wrong)
        rows, pcs = nearest(rb, wrong, a.k, tr_cache)
        for r in rows + pcs:
            r.update(fold=f, seed=s)
        nn_rows += rows
        pc_rows += pcs
        ti, pi = rb["classes"].index(a.true), rb["classes"].index(a.pred)
        for c in wrong:
            row = {"fold": f, "seed": s, "clip": c, "subject": rb["subj"][c],
                   "camera_view": rb["man"].set_index("name").loc[c, "camera_view"],
                   f"A_P_{a.true}": round(float(pa[c][ti]), 3),
                   f"A_P_{a.pred}": round(float(pa[c][pi]), 3),
                   f"B_P_{a.true}": round(float(pb[c][ti]), 3),
                   f"B_P_{a.pred}": round(float(pb[c][pi]), 3)}
            for space in ("model", "pose"):
                pcd = pd.DataFrame([r for r in pcs if r["clip"] == c and r["space"] == space])
                pcd = pcd.sort_values("min_dist")
                pcd["rank"] = np.arange(1, len(pcd) + 1)
                kn = pd.DataFrame([r for r in rows if r["clip"] == c and r["space"] == space])
                row[f"{space}_topk_share_{a.pred}"] = round(float(
                    (kn.train_class == a.pred).mean()), 2)
                row[f"{space}_topk_share_new_{a.pred}"] = round(float(
                    ((kn.train_class == a.pred) & kn.train_is_new).mean()), 2)
                near = pcd[pcd.train_class == a.pred].head(3)
                row[f"{space}_nearest_{a.pred}"] = "; ".join(
                    f"{r.train_clip.split('/')[1]}{' (new)' if r.train_is_new else ''} "
                    f"{r.min_dist:.3f} #{r.rank}" for r in near.itertuples())
                own = pcd[pcd.train_class == a.true].head(1)
                row[f"{space}_nearest_{a.true}"] = "; ".join(
                    f"{r.train_clip.split('/')[1]} {r.min_dist:.3f} #{r.rank}"
                    for r in own.itertuples())
            summ.append(row)
    nn = pd.DataFrame(nn_rows)
    nn.to_csv(out / "nearest_train_windows.csv", index=False, encoding="utf-8")
    pd.DataFrame(pc_rows).round(4).to_csv(out / "nearest_train_clips_all.csv", index=False,
                                          encoding="utf-8")
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "wrong_clips_summary.csv", index=False, encoding="utf-8")
    # which train clips appear among the top-k neighbours of the wrong windows
    votes = (nn[nn.train_class == a.pred].groupby(["space", "train_clip", "train_is_new"])
             .size().rename("topk_hits").reset_index().sort_values(["space", "topk_hits"],
                                                                     ascending=[True, False]))
    votes.to_csv(out / "topk_hits_by_train_clip.csv", index=False, encoding="utf-8")

    # 2. pose stats + sheets
    ex = pd.read_csv(REPO / a.extra, dtype={"subject_id": str})
    exd = ex[ex["class"] == a.pred]
    man = pd.read_csv(REPO / "results/stage_1b_class_subset/split/manifest.csv",
                      dtype={"subject_id": str})
    split = json.loads((REPO / "results/stage_1b_class_subset/split/split.json")
                       .read_text(encoding="utf-8"))
    dev = {n for fo in split["folds"] for n in fo["val"]}   # dev clips only (no test)
    near_kaggle = (votes[(votes.space == "model") & ~votes.train_is_new]
                   .head(3).train_clip.tolist())
    stats, rows_img = [], []
    for r in exd.itertuples():
        st, g = pose_stats(REPO / "data/processed/skeletons_v2_new_clips" / r.name)
        stats.append({"clip": r.name, "group": f"new {a.pred}", "subject": r.subject_id,
                      "camera_view": r.camera_view, "variation": r.variation,
                      "channel": r.channel, **st})
        rows_img.append(sheet_row(REPO / r.frames_dir, int(r.first_frame), g,
                                  f"NEW {r.name.split('/')[1]}"))
    for c in sorted(set(err["clip"])) + near_kaggle:
        st, g = pose_stats(REPO / "data/processed/skeletons_v2" / c)
        grp = f"wrong {a.true}" if c in set(err["clip"]) else f"nearest kaggle {a.pred}"
        mr = man.set_index("name").loc[c]
        stats.append({"clip": c, "group": grp, "subject": mr.subject_id,
                      "camera_view": mr.camera_view, **st})
        rows_img.append(sheet_row(REPO / "data/processed/frames" / c, 0, g,
                                  f"{grp.split()[0].upper()} {c.split('/')[1]}"))
    # class reference: all dev clips of both classes
    for cl in (a.true, a.pred):
        for c in sorted(n for n in dev if man.set_index("name").loc[n, "class"] == cl):
            st, _ = pose_stats(REPO / "data/processed/skeletons_v2" / c)
            stats.append({"clip": c, "group": f"all dev {cl}", **st})
    stp = pd.DataFrame(stats)
    stp.to_csv(out / "pose_stats.csv", index=False, encoding="utf-8")
    num = ["no_pose_pct", "torso_angle_med", "wrist_shoulder_motion", "hips_below_knees_pct"]
    grp_mean = stp.groupby("group")[num].median().round(2)
    grp_mean.to_csv(out / "pose_stats_group_median.csv", encoding="utf-8")
    w = max(r.shape[1] for r in rows_img)
    img = np.vstack([np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in rows_img])
    cv2.imwrite(str(out / "sheets" / f"{a.pred}_new_vs_wrong_{a.true}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, 85])

    # 3. train windows per class per fold, without / with extra clips
    cnt = []
    for f in range(len(split["folds"])):
        run = setup(REPO / a.b.format(seed=0, fold=f))
        for arm, names in (("A", run["fold"]["train"]),
                           ("B", run["fold"]["train"] + run["extra"])):
            for n in names:
                c = run["clips"][n]
                k = len(window_starts(len(c["mask"]), run["a"]["win"], run["a"]["stride"],
                                      c["mask"], 0.5, run["a"]["max_windows"]))
                cnt.append({"fold": f, "arm": arm, "class": run["classes"][run["labels"][n]],
                            "is_new": n in run["extra"], "clips": 1, "windows": k})
    cnt = pd.DataFrame(cnt)
    tab = cnt.groupby(["class", "fold", "arm"])[["clips", "windows"]].sum().unstack("arm")
    tab.columns = [f"{m}_{arm}" for m, arm in tab.columns]
    tot = cnt.groupby(["fold", "arm"])["windows"].sum().unstack("arm")
    tab["share_A_pct"] = (100 * tab["windows_A"] / tab.index.get_level_values("fold").map(
        tot["A"]).values).round(1)
    tab["share_B_pct"] = (100 * tab["windows_B"] / tab.index.get_level_values("fold").map(
        tot["B"]).values).round(1)
    tab.to_csv(out / "train_windows_per_class_fold.csv", encoding="utf-8")
    wide = tab["windows_B"].unstack("fold").astype(str) + " (" + tab["windows_A"].unstack(
        "fold").astype(str) + ")"

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print("\nwrong clips:\n" + sm.T.to_string())
    print("\ntop-k hits by train clip (class " + a.pred + "):\n" + votes.to_string(index=False))
    print("\npose stats:\n" + stp[~stp.group.str.startswith("all dev")].to_string(index=False))
    print("\ngroup medians:\n" + grp_mean.to_string())
    print("\ntrain windows per class, B (A) per fold:\n" + wide.to_string())
    print("\nshare % A -> B (fold mean):\n" + tab.groupby("class")[
        ["share_A_pct", "share_B_pct"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
