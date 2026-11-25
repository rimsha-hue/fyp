"""Summarise the per-fold research runs (validation only; the test set is not read).

Per fold (best-val epoch and last epoch): clip top-1, clip macro-F1 (over the
classes present in that val fold), window-level top-1 / macro-F1, train accuracy
at the same epoch and the train/val gap; mean and sd (ddof=1) over the folds found.
Also per-class clip F1 per fold with mean/sd, and the confusion matrix summed over
folds (each val clip appears in exactly one fold, so the sum covers every dev clip once).

Small per-fold files (no checkpoints) are copied to <out>/fold<k>/ so the numbers
can be committed; confusion matrices are written as CSV.

  python scripts/summarise_folds.py --runs "workdir/research/baseline_v2_pose0_nogate_f{fold}_run2" \
      --out results/stage_2_baseline_10cls
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.metrics import summarise  # noqa: E402
COPY = ["summary_val.json", "train_log.csv", "run_config.json"] + \
    [f"{p}_val_{t}{w}.{e}" for t in ("best", "last") for w in ("", "_window")
     for p, e in (("metrics", "json"), ("per_class", "csv"))] + \
    [f"predictions_val_{t}.csv" for t in ("best", "last")]


def mean_sd(s):
    s = pd.Series(s, dtype=float).dropna()
    return (float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else float("nan"), len(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="run dir pattern with {fold}")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="results/stage_1b_class_subset/split/manifest.csv",
                    help="for subject IDs (pooled out-of-fold bootstrap)")
    ap.add_argument("--input-checks", default="",
                    help="input_checks.csv (scripts/clip_input_checks.py): also report metrics "
                         "on accepted clips (unusable_input == False); nothing is dropped")
    a = ap.parse_args()
    unusable = set()
    if a.input_checks:
        ic = pd.read_csv(REPO / a.input_checks)
        unusable = set(ic.loc[ic["unusable_input"].astype(bool), "name"])
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)

    rows, pcs, conf, classes, found = [], [], {"best": None, "last": None}, None, []
    for k in a.folds:
        d = REPO / a.runs.format(fold=k)
        if not (d / "summary_val.json").exists():
            print(f"fold {k}: no finished run in {d} (skipped)")
            continue
        found.append(k)
        s = json.loads((d / "summary_val.json").read_text(encoding="utf-8"))
        rc = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
        if rc["args"]["fold"] != k or rc["args"].get("evaluate_test"):
            raise SystemExit(f"{d}: run_config says fold {rc['args']['fold']} / "
                             f"evaluate_test={rc['args'].get('evaluate_test')}")
        if classes is None:
            classes = rc["classes"]
        elif rc["classes"] != classes:
            raise SystemExit(f"{d}: class list differs from earlier folds")
        log = pd.read_csv(d / "train_log.csv").set_index("epoch")
        for tag in ("best", "last"):
            ep = s[tag]["epoch"]
            r = log.loc[ep]
            rows.append({
                "fold": k, "checkpoint": tag, "epoch": ep,
                "val_clips": rc["val_clips"], "train_clips": rc["train_clips"],
                "clip_top1": s[tag]["clip_top1"], "clip_macro_f1": s[tag]["clip_macro_f1"],
                "clip_macro_f1_ci95": s[tag]["clip_macro_f1_ci95"],
                "window_top1": s[tag]["window_top1"], "window_macro_f1": s[tag]["window_macro_f1"],
                "train_acc_window": float(r["train_acc"]),
                "gap_window": float(r["train_acc"]) - s[tag]["window_top1"],
                "gap_clip": float(r["train_acc"]) - s[tag]["clip_top1"],
                "val_loss": float(r["val_loss"]),
                "min_val_loss": float(log["val_loss"].min()),
                "min_val_loss_epoch": int(log["val_loss"].idxmin()),
                "val_classes_missing": ";".join(s.get("val_classes_missing", [])),
                "git_hash": rc["git_hash"][:7]})
            pc = pd.read_csv(d / f"per_class_val_{tag}.csv")
            pc["fold"], pc["checkpoint"] = k, tag
            pcs.append(pc)
            c = np.load(d / f"confusion_val_{tag}.npy")
            conf[tag] = c if conf[tag] is None else conf[tag] + c
        fd = out / f"fold{k}"
        fd.mkdir(exist_ok=True)
        for f in COPY:
            if (d / f).exists():
                shutil.copyfile(d / f, fd / f)
        for tag in ("best", "last"):
            pd.DataFrame(np.load(d / f"confusion_val_{tag}.npy"), index=classes,
                         columns=classes).to_csv(fd / f"confusion_val_{tag}.csv",
                                                 encoding="utf-8")
    if not found:
        raise SystemExit("no finished folds")

    df = pd.DataFrame(rows)
    df.to_csv(out / "folds.csv", index=False, encoding="utf-8")
    agg = {}
    for tag in ("best", "last"):
        t = df[df["checkpoint"] == tag]
        agg[tag] = {m: dict(zip(("mean", "sd", "n"), mean_sd(t[m])))
                    for m in ("clip_top1", "clip_macro_f1", "window_top1", "window_macro_f1",
                              "train_acc_window", "gap_window", "gap_clip", "epoch")}
    pc = pd.concat(pcs)
    pc = pc[pc["support"] > 0]
    tab = pc.pivot_table(index="class", columns=["checkpoint", "fold"], values="f1")
    for tag in ("best", "last"):
        tab[(tag, "mean")] = pc[pc.checkpoint == tag].groupby("class")["f1"].mean()
        tab[(tag, "sd")] = pc[pc.checkpoint == tag].groupby("class")["f1"].std(ddof=1)
    tab = tab.sort_index(axis=1)
    tab.columns = [f"{c}_{f}" if isinstance(f, str) else f"{c}_fold{f}" for c, f in tab.columns]
    tab.round(4).to_csv(out / "per_class_f1.csv", encoding="utf-8")
    for tag in ("best", "last"):
        pd.DataFrame(conf[tag], index=classes, columns=classes).to_csv(
            out / f"confusion_summed_{tag}.csv", encoding="utf-8")
    summary = {"folds_found": found, "classes": classes, "level": "validation only",
               "clip_score": "mean of window logits",
               "macro_f1_over": "classes present in each val fold",
               "train_acc_note": "train_acc is window-level, in training mode (mirror "
                                 "augmentation on), from train_log.csv",
               "aggregate": agg}
    # pooled out-of-fold: every dev clip predicted once by the fold model that did not
    # train on it; CI resamples subjects
    subj = pd.read_csv(REPO / a.manifest, dtype=str).set_index("name")["subject_id"]
    summary["pooled_out_of_fold"] = {}
    for tag in ("best", "last"):
        p = pd.concat([pd.read_csv(REPO / a.runs.format(fold=k) / f"predictions_val_{tag}.csv")
                       for k in found])
        y = np.array([classes.index(c) for c in p["true"]])
        yp = np.array([classes.index(c) if c in classes else -1 for c in p["pred"]])
        m = summarise(y, yp, len(classes), [subj[c] for c in p["clip"]], macro_over="present")
        keep = ("n", "top1", "top1_ci95", "macro_f1", "macro_f1_ci95", "bootstrap_unit")
        pm = {k: m[k] for k in keep} | {"n_eval": m["n"], "level": "clip, pooled out-of-fold",
                                        "folds": found, "checkpoint": tag}
        (out / f"metrics_pooled_{tag}.json").write_text(json.dumps(pm, indent=2),
                                                       encoding="utf-8")
        summary["pooled_out_of_fold"][tag] = pm
        print(f"pooled out-of-fold ({tag}): n {m['n']} top1 {m['top1']:.4f} {m['top1_ci95']} "
              f"macro-F1 {m['macro_f1']:.4f} {m['macro_f1_ci95']}")
        if a.input_checks:
            # same predictions, restricted to clips whose input passes the close-up rule
            acc = ~p["clip"].isin(unusable).to_numpy()
            ma = summarise(y[acc], yp[acc], len(classes),
                           [subj[c] for c in p["clip"][acc]], macro_over="present")
            pa = {k: ma[k] for k in keep} | {
                "n_eval": ma["n"], "level": "clip, pooled out-of-fold, accepted clips only",
                "excluded_unusable": sorted(p["clip"][~acc]), "folds": found,
                "checkpoint": tag}
            (out / f"metrics_pooled_{tag}_accepted.json").write_text(
                json.dumps(pa, indent=2), encoding="utf-8")
            summary["pooled_out_of_fold"][tag + "_accepted"] = pa
            per_fold = []
            for k in found:
                q = pd.read_csv(REPO / a.runs.format(fold=k) / f"predictions_val_{tag}.csv")
                q = q[~q["clip"].isin(unusable)]
                yq = np.array([classes.index(c) for c in q["true"]])
                pq = np.array([classes.index(c) if c in classes else -1 for c in q["pred"]])
                mq = summarise(yq, pq, len(classes), None, n_boot=1, macro_over="present")
                per_fold.append({"fold": k, "clips": len(q), "clip_top1": mq["top1"],
                                 "clip_macro_f1": mq["macro_f1"]})
            pf = pd.DataFrame(per_fold)
            summary["aggregate"][tag + "_accepted"] = {
                "per_fold": per_fold,
                **{mm: dict(zip(("mean", "sd", "n"), mean_sd(pf[mm])))
                   for mm in ("clip_top1", "clip_macro_f1")}}
            print(f"  accepted only ({tag}): n {ma['n']} (excluded {int((~acc).sum())}: "
                  f"{sorted(p['clip'][~acc])}) top1 {ma['top1']:.4f} macro-F1 "
                  f"{ma['macro_f1']:.4f} {ma['macro_f1_ci95']}; per-fold macro-F1 "
                  f"{pf['clip_macro_f1'].mean():.4f} +/- {pf['clip_macro_f1'].std(ddof=1):.4f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    print(df[["fold", "checkpoint", "epoch", "clip_top1", "clip_macro_f1", "window_top1",
              "window_macro_f1", "train_acc_window", "gap_window", "gap_clip",
              "min_val_loss_epoch"]].round(4).to_string(index=False))
    for tag in ("best", "last"):
        print(f"\n{tag}: " + "; ".join(f"{m} {v['mean']:.4f} +/- {v['sd']:.4f} (n={v['n']})"
                                      for m, v in agg[tag].items()))
    print("\nper-class F1:\n" + tab.round(3).to_string())
    print("\nsummed confusion (last):\n" +
          pd.DataFrame(conf["last"], index=classes, columns=[c[:6] for c in classes]).to_string())


if __name__ == "__main__":
    main()
