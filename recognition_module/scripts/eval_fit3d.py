"""Stage 10: Fit3D as an out-of-domain test of the 5 frozen final models (plan: results/stage_10_fit3d/PLAN.md).
No retraining; the class mapping (MAP) was fixed in the plan before any prediction.

Fit3D is non-commercial: every Fit3D-derived file (clip table, frames, skeletons, features, logits, per-clip
predictions) stays under workdir/research/s10_fit3d/ (git-excluded). Only aggregate metrics go to
results/stage_10_fit3d/.

  python scripts/eval_fit3d.py check  --device cuda:0  # Stage 9 pre-checks + dev rebuild checks + extractor check
  python scripts/eval_fit3d.py clips                   # clip table (main 192 trimmed + extra 18 whole videos)
  python scripts/eval_fit3d.py frames                  # frame JPGs of every clip span (quality 92, as dev)
  python scripts/extract_v2_parallel.py --workers 6 --frames-root workdir/research/s10_fit3d/frames \
      --out-root workdir/research/s10_fit3d/skeletons     # MediaPipe, v2 settings (defaults)
  python scripts/eval_fit3d.py vjepa2 --device cuda:0  # V-JEPA 2 eval features of every clip
  python scripts/eval_fit3d.py predict --device cuda:0 # 5 arms, options a and d -> workdir logits/predictions
  python scripts/eval_fit3d.py score                   # metrics -> results/stage_10_fit3d/
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.utils.checkpoint  # noqa: F401  probe.py uses it; in Stage 9 the encoder import loaded it
from sklearn.metrics import confusion_matrix, f1_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import eval_test_final as E  # noqa: E402

FIT3D = Path(os.environ.get("FIT3D_ROOT", REPO / "data/fit3d"))   # your own Fit3D copy (not shipped; licence)
W = REPO / "workdir/research/s10_fit3d"
OUT = REPO / "results/stage_10_fit3d"
SKEL = "workdir/research/s10_fit3d/skeletons"                 # relative to REPO (DataConfig root)
MAP = {"squat": "squat", "deadlift": "deadlift", "pushup": "push_up", "diamond_pushup": "push_up",
       "side_lateral_raise": "lateral_raise", "dumbbell_biceps_curls": "barbell_biceps_curl"}
MAPPED = sorted(set(MAP.values()))
CAMS = {"60457274": "front-oblique", "65906101": "front-oblique", "50591643": "back-oblique",
        "58860488": "back-oblique", "single": "back-single"}
N_BOOT = 2000
EXTRACT_CHECK = ["squat/squat_1", "push_up/push-up_9"]       # dev clips re-extracted to check the extractor


def log(msg):
    print(msg, flush=True)


def decoded_count(path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def fps_of_video(path) -> float:
    cap = cv2.VideoCapture(str(path))
    f = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(f)


# ------------------------------------------------------------------------------------------- check
def extractor_check():
    """Re-extract 2 dev clips with the v2 settings; pose values must equal data/processed/skeletons_v2."""
    root = W / "extract_check"
    if root.exists():
        shutil.rmtree(root)                       # our own scratch folder from a previous check
    for n in EXTRACT_CHECK:
        shutil.copytree(REPO / "data/processed/frames" / n, root / "frames" / n)
    classes = sorted({n.split("/")[0] for n in EXTRACT_CHECK})
    cmd = [sys.executable, str(REPO / "src/pipeline/extract_all_skeletons.py"), "--frames-root", str(root / "frames"),
           "--skeletons-root", str(root / "skeletons"), "--model", "heavy", "--running-mode", "IMAGE",
           "--num-poses", "2", "--confidence", "0.5", "--log-settings", "--store-extra-poses",
           "--no-default-skip", "--no-progress", "--only", *classes]
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    res = {"returncode": p.returncode, "clips": {}}
    for n in EXTRACT_CHECK:
        old = sorted((REPO / "data/processed/skeletons_v2" / n).glob("frame_*.json"))
        new = {f.name: f for f in (root / "skeletons" / n).glob("frame_*.json")}
        same, diff = 0, []
        for f in old:
            a = json.loads(f.read_text(encoding="utf-8"))
            b = json.loads(new[f.name].read_text(encoding="utf-8")) if f.name in new else None
            ea = {k: v for k, v in a.pop("extraction").items() if k != "git_hash"}
            eb = {k: v for k, v in b.pop("extraction").items() if k != "git_hash"} if b else None
            if b is not None and a == b and ea == eb:
                same += 1
            else:
                diff.append(f.name)
        res["clips"][n] = {"frames": len(old), "identical": same, "different": diff[:10]}
    res["pass"] = p.returncode == 0 and all(not v["different"] for v in res["clips"].values())
    return res


def cmd_check(a):
    import datetime as dt
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    pre = E.prechecks(log)
    checks = E.dev_checks(torch.device(a.device), stamp, log)
    ex = extractor_check()
    log(f"extractor check: {ex['clips']} pass {ex['pass']}")
    checks["extractor"] = ex
    checks["all_pass"] = checks["all_pass"] and ex["pass"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps({"stamp": stamp, "prechecks": pre, "checks": checks}, indent=2,
                                                default=str), encoding="utf-8")
    log(f"CHECKS {'ALL PASS' if checks['all_pass'] else 'FAILED'}")
    if not checks["all_pass"]:
        raise SystemExit(1)


# ------------------------------------------------------------------------------------------- clips
def _count(row):
    return row["video"], decoded_count(row["video"]), fps_of_video(row["video"])


def cmd_clips(a):
    info = json.loads((FIT3D / "fit3d_info.json").read_text(encoding="utf-8"))
    rows = []
    for s in info["train_subj_names"]:
        rep = json.loads((FIT3D / "fit3d_train/train" / s / "rep_ann.json").read_text(encoding="utf-8"))
        for ex in MAP:
            for cam in ("50591643", "58860488", "60457274", "65906101"):
                rows.append({"set": "main", "subject": s, "exercise": ex, "camera": cam,
                             "video": str(FIT3D / "fit3d_train/train" / s / "videos" / cam / f"{ex}.mp4"),
                             "first": int(rep[ex][0]), "last": int(rep[ex][-1]), "reps": len(rep[ex]) - 1})
    for s in info["test_subj_names"]:
        for ex in MAP:
            rows.append({"set": "extra", "subject": s, "exercise": ex, "camera": "single",
                         "video": str(FIT3D / "fit3d_test/test" / s / "videos" / f"{ex}.mp4"),
                         "first": 0, "last": -1, "reps": None})
    with Pool(6) as pool:
        counts = {v: (n, f) for v, n, f in pool.map(_count, rows)}
    for r in rows:
        n, f = counts[r["video"]]
        r["decoded_frames"], r["fps"] = n, f
        if r["last"] < 0:
            r["last"] = n - 1
        assert 0 <= r["first"] < r["last"] < n, r
        r["frames"] = r["last"] - r["first"] + 1
        r["label"] = MAP[r["exercise"]]
        r["view"] = CAMS[r["camera"]]
        r["name"] = f"{r['exercise']}__{r['subject']}/{r['subject']}_{r['exercise']}_{r['camera']}"
    df = pd.DataFrame(rows)
    assert len(df) == 210 and (df.set == "main").sum() == 192 and df.name.is_unique
    W.mkdir(parents=True, exist_ok=True)
    df.to_csv(W / "clips.csv", index=False)
    log(f"{len(df)} clips, {df.frames.sum()} frames (main {df[df.set == 'main'].frames.sum()}, "
        f"extra {df[df.set == 'extra'].frames.sum()}); fps {sorted(df.fps.round(2).unique())}")


# ------------------------------------------------------------------------------------------ frames
def _dump(r):
    od = W / "frames" / r["name"]
    if od.exists() and len(list(od.glob("frame_*.jpg"))) == r["frames"]:
        return r["name"], 0
    od.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(r["video"])
    k, saved = 0, 0
    while k <= r["last"]:
        ok, fr = cap.read()
        if not ok:
            break
        if k >= r["first"]:
            cv2.imwrite(str(od / f"frame_{k - r['first']:06d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
        k += 1
    cap.release()
    assert saved == r["frames"], (r["name"], saved, r["frames"])
    return r["name"], saved


def cmd_frames(a):
    df = pd.read_csv(W / "clips.csv")
    with Pool(6) as pool:
        res = pool.map(_dump, df.to_dict("records"))
    log(f"frames: {sum(n for _, n in res)} written, {sum(1 for _, n in res if n == 0)} clips already complete")


# ------------------------------------------------------------------------------------------ vjepa2
def cmd_vjepa2(a):
    from vjepa2_features import load_encoder
    df = pd.read_csv(W / "clips.csv")
    device = torch.device(a.device)
    enc = load_encoder(device)
    src = {r["name"]: {"kind": "span", "path": r["video"], "first": int(r["first"]), "last": int(r["last"])}
           for r in df.to_dict("records")}
    from train_vjepa2_probe import key
    todo = [n for n in df.name if not (W / "vjepa2/eval" / f"{key(n)}.npy").exists()]
    E.vjepa2_extract(todo, src, W / "vjepa2", enc, device, SKEL, log)
    log(f"vjepa2 features: {len(todo)} extracted, {len(df) - len(todo)} already there")


# ----------------------------------------------------------------------------------------- predict
NO_PRED = "no_prediction"


def window_logits_or_nan(net, layout, clips, names, labels_of, stride, device):
    """E.window_clip_logits over the clips that have at least one valid window at this stride (training rule
    min_present 0.5, unchanged); the other clips get NaN rows (PLAN.md addendum: scored as no_prediction)."""
    from src.research.dataset_v2 import WindowDataset
    drop = set(WindowDataset(clips=clips, names=names, labels=labels_of, layout=layout, win=60, stride=stride,
                             max_windows=None, train=False).dropped_clips)
    keep = [n for n in names if n not in drop]
    r = E.window_clip_logits(net, layout, clips, keep, labels_of, stride, device)
    rows = [names.index(n) for n in keep]
    out = {}
    for k in ("plain", "mirror"):
        full = np.full((len(names), r[k].shape[1]), np.nan)
        full[rows] = r[k]
        out[k] = full
    return out, sorted(drop)


def to_pred(L, classes):
    """argmax class name per row; an all-NaN row (no valid window) -> NO_PRED."""
    nan = np.isnan(L).all(1)
    p = np.array(classes, dtype=object)[np.where(nan, 0, np.nan_to_num(L, nan=-np.inf).argmax(1))]
    p[nan] = NO_PRED
    return p


def cmd_predict(a):
    from src.pipeline.make_relative_coords import process_video
    from src.research.dataset_v2 import load_or_build
    from train_vjepa2_probe import predict
    pre = E.prechecks(log, run_pytest=False)                  # checkpoint SHA-256 again
    device = torch.device(a.device)
    df = pd.read_csv(W / "clips.csv")
    names = list(df.name)
    classes = E.run_config("efficientgcn", 0)["classes"]
    labels_of = {n: classes.index(l) for n, l in zip(df.name, df.label)}
    fps_of = dict(zip(df.name, df.fps))
    for n in names:                                           # every frame has its skeleton JSON
        nf = len(list((REPO / SKEL / n).glob("frame_*.json")))
        assert nf == int(df.loc[df.name == n, "frames"].iloc[0]), (n, nf)
    logits, preds, dropped = {}, [], {}

    dcfg = E.window_dcfg(E.run_config("efficientgcn", 0), SKEL)
    clips = load_or_build(names, fps_of, dcfg, REPO, W / "cache", log=lambda *x: None)
    for arm in E.WINDOW_ARMS:
        nets = {s: E.window_net(arm, s, device) for s in (0, 1)}
        r = {}
        for s in (0, 1):
            for st in (E.TRAIN_STRIDE, E.DENSE):
                r[(s, st)], dropped[f"stride_{st}"] = window_logits_or_nan(
                    nets[s][0], nets[s][2].layout, clips, names, labels_of, st, device)
        logits[arm] = {"a": {s: r[(s, E.TRAIN_STRIDE)]["plain"] for s in (0, 1)},
                       "d": E.option_d({s: r[(s, E.DENSE)]["plain"] for s in (0, 1)},
                                       {s: r[(s, E.DENSE)]["mirror"] for s in (0, 1)})[1]}
        log(f"  {arm}: done")
    log(f"  clips with no valid window (scored as {NO_PRED}): {dropped}")

    for n in names:
        process_video(REPO / SKEL / n, W / "rel" / n, align_shoulders=False, skip_existing=False)
    E.original_inputs(names, W / "rel", W / "orig_data", [labels_of[n] for n in names])
    o = {s: E.original_logits(*E.original_net(s, device), W / "orig_data", device) for s in (0, 1)}
    logits["original"] = {"a": {s: o[s]["plain"] for s in (0, 1)},
                          "d": E.option_d({s: o[s]["plain"] for s in (0, 1)}, {s: o[s]["mirror"] for s in (0, 1)})[1]}
    log("  original: done")

    v = {}
    for s in (0, 1):
        probe, _ = E.vjepa2_probe(s, device)
        pl, mi = predict(probe, names, W / "vjepa2", device)
        v[s] = (pl.mean(1), mi.mean(1))
    logits["vjepa2"] = {"a": {s: v[s][0] for s in (0, 1)},
                        "d": E.option_d({s: v[s][0] for s in (0, 1)}, {s: v[s][1] for s in (0, 1)})[1]}
    log("  vjepa2: done")

    for arm, L in logits.items():
        for s in (0, 1):
            preds.append(pd.DataFrame({"arm": arm, "option": "a", "seed": s, "name": names,
                                       "pred": to_pred(L["a"][s], classes)}))
        preds.append(pd.DataFrame({"arm": arm, "option": "d", "seed": "ens", "name": names,
                                   "pred": to_pred(L["d"], classes)}))
        np.savez(W / f"logits_{arm}.npz", names=np.array(names), classes=np.array(classes),
                 a0=L["a"][0], a1=L["a"][1], d=L["d"])
    pd.concat(preds).merge(df[["name", "set", "subject", "exercise", "camera", "view", "label"]], on="name") \
        .to_csv(W / "predictions_clips.csv", index=False)
    (W / "predict_info.json").write_text(json.dumps({"prechecks": pre, "clips": len(names),
                                                     "no_valid_window": dropped}, indent=2,
                                                    default=str), encoding="utf-8")
    log(f"predictions: {len(names)} clips x 5 arms -> {W / 'predictions_clips.csv'}")


# ------------------------------------------------------------------------------------------- score
def macro5(t, p):
    return f1_score(t, p, labels=MAPPED, average="macro", zero_division=0)


def cluster_boot(subjects, n=N_BOOT, seed=0):
    """Index arrays of a subject-clustered bootstrap (resample subjects, keep all their clips)."""
    subjects = np.asarray(subjects)
    groups = {s: np.flatnonzero(subjects == s) for s in sorted(set(subjects))}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    return [np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))]) for _ in range(n)]


def clip_boot(n_clips, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n_clips, n_clips) for _ in range(n)]


def ci(vals):
    return [round(float(np.percentile(vals, q)), 4) for q in (2.5, 97.5)]


def score_set(P, sub, boot_c, boot_k):
    """P[(arm, opt)] = list of prediction arrays (seeds); sub = rows of one set (truth in 'label')."""
    t = sub["label"].values
    rows = []

    def metric(preds, idx, f):
        return float(np.mean([f(t[idx], p[idx]) for p in preds]))
    acc = lambda tt, pp: float((tt == pp).mean())          # noqa: E731
    absent = lambda tt, pp: float((~np.isin(pp, MAPPED) & (pp != NO_PRED)).mean())   # noqa: E731
    nopred = lambda tt, pp: float((pp == NO_PRED).mean())   # noqa: E731
    allidx = np.arange(len(t))
    for (arm, opt), preds in P.items():
        r = {"arm": arm, "option": opt, "clips": len(t), "subjects": sub.subject.nunique()}
        if opt == "a":
            for s, p in enumerate(preds):
                r[f"macro_f1_s{s}"] = round(macro5(t, p), 4)
                r[f"acc_s{s}"] = round(acc(t, p), 4)
        r["acc"] = round(metric(preds, allidx, acc), 4)
        r["macro_f1"] = round(metric(preds, allidx, macro5), 4)
        r["macro_f1_ci_subject"] = ci([metric(preds, i, macro5) for i in boot_c])
        r["macro_f1_ci_clip"] = ci([metric(preds, i, macro5) for i in boot_k])
        r["acc_ci_subject"] = ci([metric(preds, i, acc) for i in boot_c])
        r["absent_class_pct"] = round(100 * metric(preds, allidx, absent), 2)
        r["no_prediction_pct"] = round(100 * metric(preds, allidx, nopred), 2)
        for ref_opt in sorted({opt, "d"}):
            ref = P[("efficientgcn", ref_opt)]
            if arm == "efficientgcn" and ref_opt == opt:
                continue
            k = f"diff_vs_efficientgcn_{ref_opt}"
            r[k] = round(r["macro_f1"] - metric(ref, allidx, macro5), 4)
            r[k + "_ci_subject"] = ci([metric(preds, i, macro5) - metric(ref, i, macro5) for i in boot_c])
        rows.append(r)
    return rows


def cmd_score(a):
    pr = pd.read_csv(W / "predictions_clips.csv", dtype={"seed": str})
    df = pd.read_csv(W / "clips.csv").set_index("name")
    classes = E.run_config("efficientgcn", 0)["classes"]
    absent_cls = [c for c in classes if c not in MAPPED]
    OUT.mkdir(parents=True, exist_ok=True)
    arms = E.ARMS
    rows, pcf, abs_rows = [], [], []
    unpredicted = set(pr.loc[pr.pred == NO_PRED, "name"])      # PLAN.md addendum: reference line only
    sets = (("main", df.set == "main"), ("extra", df.set == "extra"), ("all", df.set.notna()),
            ("all_predicted", ~df.index.isin(unpredicted)))
    for set_name, mask in sets:
        sub = df[mask].reset_index()
        P = {}
        for arm in arms:
            for opt in ("a", "d"):
                q = pr[(pr.arm == arm) & (pr.option == opt)]
                P[(arm, opt)] = [q[q.seed == s].set_index("name").loc[sub.name, "pred"].values
                                 for s in sorted(q.seed.unique())]
        boot_c, boot_k = cluster_boot(sub.subject.values), clip_boot(len(sub))
        for r in score_set(P, sub, boot_c, boot_k):
            rows.append({"set": set_name, **r})
        t = sub.label.values
        for (arm, opt), preds in P.items():
            f = np.mean([f1_score(t, p, labels=MAPPED, average=None, zero_division=0) for p in preds], axis=0)
            pcf.append({"set": set_name, "arm": arm, "option": opt, **dict(zip(MAPPED, np.round(f, 3)))})
            for c in MAPPED:
                m = t == c
                abs_rows.append({"set": set_name, "arm": arm, "option": opt, "true": c, "clips": int(m.sum()),
                                 **{f"pred_{k}_pct": round(100 * float(np.mean([(p[m] == k).mean() for p in preds])), 1)
                                    for k in absent_cls + [NO_PRED]}})
            if set_name in ("main", "all"):
                cols = classes + [NO_PRED]
                cm = confusion_matrix(np.tile(t, len(preds)), np.concatenate(preds), labels=cols)
                pd.DataFrame(cm, index=cols, columns=cols).loc[MAPPED].to_csv(
                    OUT / f"confusion_{set_name}_{arm}_{opt}.csv")
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(summ.to_json(orient="records", indent=2), encoding="utf-8")
    pd.DataFrame(pcf).to_csv(OUT / "per_class_f1.csv", index=False)
    pd.DataFrame(abs_rows).to_csv(OUT / "absent_class_predictions.csv", index=False)

    # breakdowns over all 210 clips: view (a and d), Fit3D exercise and subject (d)
    full = pr.merge(df[[]].reset_index(), on="name")
    full["correct"] = full.pred == full.label
    full["no_pred"] = full.pred == NO_PRED
    full["absent"] = ~full.pred.isin(MAPPED) & ~full.no_pred
    bv = []
    for (arm, opt, view), g in full.groupby(["arm", "option", "view"]):
        bv.append({"arm": arm, "option": opt, "view": view, "clips": g.name.nunique(),
                   "acc": round(g.correct.mean(), 4),
                   "macro_f1": round(float(np.mean([macro5(h.label.values, h.pred.values)
                                                    for _, h in g.groupby("seed")])), 4),
                   "absent_class_pct": round(100 * g.absent.mean(), 2),
                   "no_prediction_pct": round(100 * g.no_pred.mean(), 2)})
    pd.DataFrame(bv).to_csv(OUT / "by_view.csv", index=False)
    d = full[full.option == "d"]
    d.pivot_table(index="exercise", columns="arm", values="correct", aggfunc="mean").round(4) \
        .assign(clips=d.groupby("exercise").name.nunique() / 1).to_csv(OUT / "by_exercise_d.csv")
    d.pivot_table(index="subject", columns="arm", values="correct", aggfunc="mean").round(4) \
        .assign(clips=d.groupby("subject").name.nunique() / 1).to_csv(OUT / "by_subject_d.csv")
    pd.set_option("display.width", 250)
    cols = ["set", "arm", "option", "acc", "macro_f1", "macro_f1_ci_subject", "absent_class_pct",
            "no_prediction_pct", "diff_vs_efficientgcn_d", "diff_vs_efficientgcn_d_ci_subject"]
    log(summ[cols].to_string(index=False))
    log(pd.DataFrame(bv).query("option == 'd'").to_string(index=False))
    log(pd.read_csv(OUT / "by_exercise_d.csv").to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "clips", "frames", "vjepa2", "predict", "score"])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"check": cmd_check, "clips": cmd_clips, "frames": cmd_frames, "vjepa2": cmd_vjepa2,
     "predict": cmd_predict, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
