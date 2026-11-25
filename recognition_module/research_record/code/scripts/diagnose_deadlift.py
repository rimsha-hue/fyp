"""Stage 6 diagnosis: why does A3 over-predict deadlift? (no training; test set not read)

Inference only (CPU) with the saved last.pt of the Stage 6 runs on each fold's VAL clips.
Window -> source frames: windows are cut on the 30-fps resampled timeline; source frame
index = round(t * src_fps / 30) into the clip's sorted skeleton JSONs.

Outputs (--out):
  windows.csv          every val window of A2 and A3 (both seeds): prediction, p(deadlift),
                       p(true), source frames, % frames present, % body joints missing or
                       low-visibility (< 0.5) in the window
  target_clips.csv     A3 clips predicted deadlift wrongly, and deadlifts A3 called something
                       else (any seed), with the same clip in A2
  timeline_<clip>.png  per-window p(deadlift) / p(true) over time, A2 vs A3, both seeds
  sheets/<clip>.jpg    skeleton overlays: 4 frames per window across the clip (A3 seed 0),
                       window colour = A3 prediction
  quality_by_clip.csv  per dev clip: % frames missing, % body joints low-vis, jitter, body size
  quality_groups.csv   the same summarised: Instagram deadlift / other deadlift / other classes
  deadlift_people.csv  deadlift clips and windows per person (train windows = max 20 per clip)
  deadlift_train_share.csv  per A3/A2 fold: deadlift train windows per person and share

  python scripts/diagnose_deadlift.py --out results/stage_6_sgkf_split/deadlift_diag
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src import model as models  # noqa: E402
from src.research.dataset_v2 import DataConfig, WindowDataset, load_or_build  # noqa: E402
from src.research.preprocess import PreprocessConfig  # noqa: E402
from src.research.quality import load_candidates  # noqa: E402
from src.research.skeleton_layout import body_graph  # noqa: E402
from src.research.split import classes_from_split  # noqa: E402
from src.research.windows import window_starts  # noqa: E402

D = "results/stage_6_sgkf_split"
SPLITS = {"A2": f"{D}/split_dev_sgkf_v3_no_instagram.json", "A3": f"{D}/split_dev_sgkf_v3.json"}
RUN = "workdir/research/s6_sgkf_{arm}_s{seed}_f{fold}"
ROOT = "data/processed/skeletons_v2_dev_v3"
WIN = 60
# MediaPipe indices of the 19 body joints used (head + body, no hands)
BODY = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32), (0, 11), (0, 12)]
COL = {"deadlift": (0, 0, 255), "true": (0, 200, 0), "other": (0, 165, 255)}


def raw_clip(name):
    """Per source frame: pose[0] image coords, vis, frame file, image size."""
    d = REPO / ROOT / name
    files = sorted(d.glob("frame_*.json"))
    cands = load_candidates(d)
    T = len(files)
    img = np.full((T, 33, 2), np.nan, np.float32)
    vis = np.zeros((T, 33), np.float32)
    for t, cs in enumerate(cands):
        if cs:
            img[t], vis[t] = cs[0]["img"], cs[0]["vis"]
    j0 = json.loads(files[0].read_text(encoding="utf-8"))
    frames = [json.loads(f.read_text(encoding="utf-8"))["frame"] for f in files]
    return {"img": img, "vis": vis, "frames": frames, "W": j0["width"], "H": j0["height"]}


def frame_path(name, frame_file, man):
    fd = man.loc[name, "frames_dir"] if "frames_dir" in man.columns else np.nan
    base = REPO / fd if isinstance(fd, str) and fd else REPO / "data/processed/frames" / name
    return base / frame_file


def src_range(s, fps, T):
    a = int(round(s * fps / 30.0))
    b = int(round((s + WIN - 1) * fps / 30.0))
    return min(a, T - 1), min(b, T - 1)


def run_windows(man, classes, labels_of, fps_of, dcfg, g, device):
    rows = []
    for arm, sp in SPLITS.items():
        split = json.loads((REPO / sp).read_text(encoding="utf-8"))
        for seed in (0, 1):
            for fold in range(5):
                out = REPO / RUN.format(arm=arm.lower(), seed=seed, fold=fold)
                val = split["folds"][fold]["val"]
                clips = load_or_build(val, fps_of, dcfg, REPO, REPO / "data/processed/cache_research",
                                      log=lambda *a: None)
                ds = WindowDataset(clips=clips, names=val, labels=labels_of, layout=g.layout,
                                   win=WIN, stride=15, max_windows=None, train=False)
                cfg = yaml.safe_load(open(REPO / "configs/3001.yaml", encoding="utf-8"))
                net = models.create(cfg["model_type"], **cfg["model_args"],
                                    data_shape=[3, 4, WIN, g.num_node, 1],
                                    num_class=len(classes), A=torch.Tensor(g.A),
                                    parts=g.parts).to(device)
                net.load_state_dict(torch.load(out / "last.pt", map_location=device))
                net.eval()
                probs = []
                with torch.no_grad():
                    for x, _, _ in torch.utils.data.DataLoader(ds, batch_size=64):
                        probs.append(torch.softmax(net(x.float().to(device))[0], 1).cpu().numpy())
                probs = np.concatenate(probs)
                for i, (ci, s) in enumerate(ds.items):
                    n = ds.names[ci]
                    c = clips[n]
                    jm = c["joint_mask"][s:s + WIN]
                    m = c["mask"][s:s + WIN]
                    rows.append({"arm": arm, "seed": seed, "fold": fold, "clip": n,
                                 "true": man.loc[n, "class"], "start30": s,
                                 "pred": classes[probs[i].argmax()],
                                 "p_pred": probs[i].max(),
                                 "p_deadlift": probs[i][classes.index("deadlift")],
                                 "p_true": probs[i][classes.index(man.loc[n, "class"])],
                                 "present_pct": 100 * m.mean(),
                                 "joint_missing_pct": 100 * (1 - jm[m].mean()) if m.any() else 100.0})
                print(f"  {arm} s{seed} f{fold}: {len(ds)} windows")
    return pd.DataFrame(rows)


def add_raw(win, man, raws):
    a, b, lv, fa, fb = [], [], [], [], []
    for r in win.itertuples():
        rc = raws[r.clip]
        T = len(rc["frames"])
        s, e = src_range(r.start30, man.loc[r.clip, "effective_fps"], T)
        v = rc["vis"][s:e + 1][:, BODY]
        a.append(s)
        b.append(e)
        fa.append(rc["frames"][s])
        fb.append(rc["frames"][e])
        lv.append(100 * (v < 0.5).mean())
    return win.assign(src_first=a, src_last=b, frame_first=fa, frame_last=fb,
                      lowvis_or_missing_pct=lv)


def draw(img, pts, vis, color):
    h, w = img.shape[:2]
    if not np.isfinite(pts).all():
        return img
    p = (pts * [w, h]).astype(int)
    for i, j in EDGES:
        if vis[i] > 0.5 and vis[j] > 0.5:
            cv2.line(img, tuple(p[i]), tuple(p[j]), color, 3)
    for k in BODY:
        cv2.circle(img, tuple(p[k]), 4, color if vis[k] > 0.5 else (128, 128, 128), -1)
    return img


def sheet(clip, wins, man, raw, outp, tile=220):
    """One row per window (max 12 rows, evenly spaced): 4 frames across the window."""
    w = wins.sort_values("start30")
    if len(w) > 12:
        w = w.iloc[np.linspace(0, len(w) - 1, 12).round().astype(int)]
    true = man.loc[clip, "class"]
    rows = []
    for r in w.itertuples():
        tiles = []
        for f in np.linspace(r.src_first, r.src_last, 4).round().astype(int):
            im = cv2.imread(str(frame_path(clip, raw["frames"][f], man)))
            if im is None:
                im = np.zeros((raw["H"], raw["W"], 3), np.uint8)
            col = COL["deadlift"] if r.pred == "deadlift" else (
                COL["true"] if r.pred == true else COL["other"])
            im = draw(im, raw["img"][f], raw["vis"][f], col)
            s = tile / max(im.shape[:2])
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)))
            pad = np.zeros((tile, tile, 3), np.uint8)
            pad[:im.shape[0], :im.shape[1]] = im
            tiles.append(pad)
        lab = np.full((tile, 300, 3), 255, np.uint8)
        for k, txt in enumerate([f"frames {r.src_first}-{r.src_last}",
                                 f"pred {r.pred} {r.p_pred:.2f}",
                                 f"p(deadlift) {r.p_deadlift:.2f}",
                                 f"p({true[:12]}) {r.p_true:.2f}",
                                 f"lowvis/miss {r.lowvis_or_missing_pct:.0f}%"]):
            cv2.putText(lab, txt, (6, 30 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        COL["deadlift"] if "pred deadlift" in txt else (0, 0, 0), 1)
        rows.append(np.hstack([lab] + tiles))
    head = np.full((40, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{clip}  (true {true}; A3 seed 0 windows; red = predicted deadlift, "
                f"green = correct, orange = other)", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 1)
    cv2.imwrite(str(outp), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def timeline(clip, win, outp):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3), sharey=True)
    for ax, arm in zip(axes, ["A2", "A3"]):
        for seed, ls in [(0, "-"), (1, "--")]:
            w = win[(win["clip"] == clip) & (win.arm == arm) & (win.seed == seed)].sort_values("start30")
            if len(w):
                ax.plot(w.src_first, w.p_deadlift, "r" + ls, label=f"p(deadlift) s{seed}")
                ax.plot(w.src_first, w.p_true, "g" + ls, label=f"p(true) s{seed}")
        ax.set_title(f"{arm}")
        ax.set_xlabel("window start (source frame)")
    axes[0].set_ylabel("probability")
    axes[1].legend(fontsize=7)
    fig.suptitle(clip, fontsize=9)
    fig.tight_layout()
    fig.savefig(outp, dpi=90)
    plt.close(fig)


def quality(pool, man, raws):
    rows = []
    for n in pool:
        rc = raws[n]
        pres = np.isfinite(rc["img"]).all(axis=(1, 2))
        v = rc["vis"][pres][:, BODY]
        img = rc["img"][pres][:, BODY]
        # jitter: median over joints of mean |2nd difference| (image coords, frame-height units),
        # divided by body height so close and far cameras compare
        h = np.nanmedian(img[:, :, 1].max(1) - img[:, :, 1].min(1)) if len(img) else np.nan
        acc = np.abs(np.diff(img, n=2, axis=0)).sum(-1) if len(img) > 2 else np.full((1, 19), np.nan)
        rows.append({"clip": n, "class": man.loc[n, "class"], "source": man.loc[n, "source"],
                     "subject": man.loc[n, "subject_id"], "frames": len(pres),
                     "missing_frames_pct": 100 * (1 - pres.mean()),
                     "lowvis_joints_pct": 100 * (v < 0.5).mean() if len(v) else 100.0,
                     "lower_body_lowvis_pct": 100 * (v[:, 11:] < 0.5).mean() if len(v) else 100.0,
                     "body_height_frac": h,
                     "jitter_rel": float(np.nanmedian(acc.mean(0)) / h) if h and h > 0 else np.nan,
                     "portrait": rc["H"] > rc["W"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{D}/deadlift_diag")
    ap.add_argument("--skip-inference", action="store_true")
    a = ap.parse_args()
    out = REPO / a.out
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    (out / "timelines").mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(REPO / f"{D}/manifest_dev_v3.csv", dtype={"subject_id": str})
    man = man.drop_duplicates("name").set_index("name")
    man["source"] = man["source"].fillna("dev")
    v3 = pd.read_csv(REPO / "results/stage_4_new_data_v3/extra_train_manifest_v3.csv").set_index("name")
    man["frames_dir"] = v3["frames_dir"].reindex(man.index)
    split3 = json.loads((REPO / SPLITS["A3"]).read_text(encoding="utf-8"))
    pool = sorted(n for f in split3["folds"] for n in f["val"])
    assert not set(pool) & set(split3["test"])
    classes = classes_from_split(man.reset_index(), split3)
    labels_of = {n: classes.index(man.loc[n, "class"]) for n in pool}
    fps_of = {n: float(man.loc[n, "effective_fps"]) for n in pool}
    g = body_graph(include_head=True, include_hands=False)
    dcfg = DataConfig(ROOT, "world", False, "pose0",
                      PreprocessConfig(include_hands=False, smoothing="savgol", max_gap=5,
                                       target_fps=30.0))

    print("raw skeletons ...")
    raws = {n: raw_clip(n) for n in pool}

    if a.skip_inference and (out / "windows.csv").exists():
        win = pd.read_csv(out / "windows.csv")
    else:
        print("window inference (CPU, last.pt) ...")
        win = run_windows(man, classes, labels_of, fps_of, dcfg, g, torch.device("cpu"))
        win = add_raw(win, man, raws)
        win.round(4).to_csv(out / "windows.csv", index=False)

    # clip-level (mean logits ~ we use saved clip predictions for the target list)
    cp = pd.read_csv(REPO / f"{D}/a3_vs_a2/predictions_val_last_all.csv")
    a3 = cp[cp.arm == "A3"]
    tgt = sorted(set(a3[(a3.pred == "deadlift") & (a3.true != "deadlift")]["clip"])
                 | set(a3[(a3.true == "deadlift") & (a3.pred != "deadlift")]["clip"]))
    t = cp[cp["clip"].isin(tgt)].pivot_table(index=["clip", "true", "fold"], columns=["arm", "seed"],
                                          values="pred", aggfunc="first")
    wsum = win[win["clip"].isin(tgt)].groupby(["clip", "arm"]).agg(
        windows=("pred", "size"), win_pred_deadlift_pct=("pred", lambda s: 100 * (s == "deadlift").mean()),
        mean_p_deadlift=("p_deadlift", "mean"), present_pct=("present_pct", "mean"),
        lowvis_or_missing_pct=("lowvis_or_missing_pct", "mean")).unstack("arm")
    t.columns = [f"pred_{a}_s{s}" for a, s in t.columns]
    wsum.columns = [f"{c}_{a}" for c, a in wsum.columns]
    tc = t.reset_index().merge(wsum.reset_index(), on="clip")
    tc["subject"] = tc["clip"].map(man["subject_id"])
    tc["source"] = tc["clip"].map(man["source"])
    tc.round(3).to_csv(out / "target_clips.csv", index=False)
    print("\ntarget clips:\n" + tc.round(2).to_string(index=False))

    for c in tgt:
        timeline(c, win, out / "timelines" / (c.replace("/", "__") + ".png"))
        w = win[(win["clip"] == c) & (win.arm == "A3") & (win.seed == 0)]
        sheet(c, w, man, raws[c], out / "sheets" / (c.replace("/", "__") + ".jpg"))

    # window-level deadlift over-prediction overall (A3 vs A2, shared clips)
    shared = set(win[win.arm == "A2"]["clip"])
    ws = win[win["clip"].isin(shared)]
    over = ws.groupby(["arm", "true"]).apply(
        lambda d: 100 * (d.pred == "deadlift").mean(), include_groups=False).unstack("arm")
    over.round(2).to_csv(out / "window_pred_deadlift_pct_by_true_class.csv")
    print("\n% of windows predicted deadlift, by true class (shared clips, both seeds):\n"
          + over.round(1).to_string())

    q = quality(pool, man, raws)
    q.round(4).to_csv(out / "quality_by_clip.csv", index=False)
    q["group"] = np.where(q["class"] == "deadlift",
                          np.where(q.source == "instagram_v3", "deadlift_instagram",
                                   "deadlift_other"),
                          np.where(q.source == "instagram_v3", "other_class_instagram",
                                   "other_class"))
    cols = ["missing_frames_pct", "lowvis_joints_pct", "lower_body_lowvis_pct",
            "body_height_frac", "jitter_rel", "portrait"]
    qg = q.groupby("group").agg(clips=("clip", "size"), **{c: (c, "median") for c in cols[:-1]},
                                portrait_pct=("portrait", lambda s: 100 * s.mean()))
    qg.round(4).to_csv(out / "quality_groups.csv")
    print("\nskeleton quality (median per clip):\n" + qg.round(3).to_string())

    # per person: deadlift
    dl = [n for n in pool if man.loc[n, "class"] == "deadlift"]
    pp = []
    for n in dl:
        z = np.load(REPO / "data/processed/cache_research" / dcfg.key() / (n.replace("/", "__") + ".npz"))
        m = z["mask"]
        pp.append({"clip": n, "subject": man.loc[n, "subject_id"], "source": man.loc[n, "source"],
                   "frames30": len(m),
                   "train_windows": len(window_starts(len(m), WIN, 15, m, 0.5, 20)),
                   "val_windows": len(window_starts(len(m), WIN, 15, m, 0.5, None))})
    pp = pd.DataFrame(pp)
    pers = pp.groupby(["subject", "source"]).agg(clips=("clip", "size"),
                                                 train_windows=("train_windows", "sum"),
                                                 val_windows=("val_windows", "sum")).reset_index()
    pers["train_window_share_pct"] = 100 * pers.train_windows / pers.train_windows.sum()
    fold_of = {n: k for k, f in enumerate(split3["folds"]) for n in f["val"]}
    pers["fold"] = pers.subject.map(
        {man.loc[n, "subject_id"]: fold_of[n] for n in dl})
    pers = pers.sort_values("train_windows", ascending=False)
    pers.round(2).to_csv(out / "deadlift_people.csv", index=False)
    print(f"\ndeadlift: {len(dl)} clips, {pers.subject.nunique()} people\n"
          + pers.round(1).to_string(index=False))

    share = []
    for arm, sp in SPLITS.items():
        s = json.loads((REPO / sp).read_text(encoding="utf-8"))
        for k, f in enumerate(s["folds"]):
            tr = pp[pp["clip"].isin(f["train"])]
            tot = tr.train_windows.sum()
            top = tr.groupby("subject").train_windows.sum().sort_values(ascending=False)
            allw = 0
            for n in f["train"]:
                z = np.load(REPO / "data/processed/cache_research" / dcfg.key()
                            / (n.replace("/", "__") + ".npz"))
                allw += len(window_starts(len(z["mask"]), WIN, 15, z["mask"], 0.5, 20))
            share.append({"arm": arm, "fold": k, "deadlift_train_clips": len(tr),
                          "deadlift_train_windows": int(tot),
                          "deadlift_share_of_all_train_windows_pct": 100 * tot / allw,
                          "top_person": top.index[0], "top_person_share_pct": 100 * top.iloc[0] / tot,
                          "instagram_share_pct": 100 * tr[tr.source == "instagram_v3"].train_windows.sum() / tot})
    share = pd.DataFrame(share)
    share.round(2).to_csv(out / "deadlift_train_share.csv", index=False)
    print("\ndeadlift share of TRAIN windows per fold:\n" + share.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
