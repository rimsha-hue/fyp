"""Compare two experiment arms over folds x seeds (validation only; test not read).

For every fold, the metric is averaged over the seeds of each arm; the decision rule
(fixed before the runs, Stage 2): the change is a GAIN if the paired per-fold difference
(arm B - arm A, last-epoch clip macro-F1, seed-mean) is > 0 in >= --min-folds folds AND
the mean difference exceeds the sd of the per-fold differences; NOT WORSE if it is not
worse by the same rule; otherwise WORSE.

Reports per fold (both arms, each seed and the seed mean): clip top-1 / macro-F1 (last
and best epoch), window top-1, train accuracy and window train/val gap, number of extra
clips used; per-class F1 (mean over folds x seeds); summed confusion per arm; and a
separate block for --focus-fold.

  python scripts/compare_arms.py --a "workdir/research/s4_base_s{seed}_f{fold}" \
      --b "workdir/research/s4_extra_s{seed}_f{fold}" --names "A1" "A1 + new data" \
      --out results/stage_4_new_data/experiment
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FOCUS_CLASSES = ["squat", "lateral_raise", "leg_raises", "deadlift"]


def load_run(d):
    s = json.loads((d / "summary_val.json").read_text(encoding="utf-8"))
    rc = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    if rc["args"].get("evaluate_test"):
        raise SystemExit(f"{d}: evaluate_test is set")
    log = pd.read_csv(d / "train_log.csv").set_index("epoch")
    last = s["last"]
    tr = float(log.loc[last["epoch"], "train_acc"])
    return {"clip_top1": last["clip_top1"], "clip_macro_f1": last["clip_macro_f1"],
            "best_clip_macro_f1": s["best"]["clip_macro_f1"], "best_epoch": s["best"]["epoch"],
            "window_top1": last["window_top1"], "train_acc_window": tr,
            "gap_window": tr - last["window_top1"], "val_clips": rc["val_clips"],
            "extra_clips": len(rc.get("extra_train_clips", [])),
            "extra_dropped": len(rc.get("extra_train_dropped_same_person_in_val", [])),
            "git_hash": rc["git_hash"][:7], "classes": rc["classes"]}, \
        pd.read_csv(d / "per_class_val_last.csv"), np.load(d / "confusion_val_last.npy"), \
        pd.read_csv(d / "predictions_val_last.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="arm A run dir pattern with {seed} and {fold}")
    ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--min-folds", type=int, default=4)
    ap.add_argument("--focus-fold", type=int, default=1)
    ap.add_argument("--pair", nargs=2, default=["deadlift", "tricep_dips"],
                    help="true / predicted class whose val errors are counted per arm and fold")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows, pcs, conf, preds = [], [], {}, []
    for arm, pat in (("A", a.a), ("B", a.b)):
        for f in a.folds:
            for s in a.seeds:
                d = REPO / pat.format(seed=s, fold=f)
                r, pc, cm, pr = load_run(d)
                classes = r.pop("classes")
                rows.append({"arm": arm, "fold": f, "seed": s, **r})
                pc["arm"], pc["fold"], pc["seed"] = arm, f, s
                pcs.append(pc)
                conf[arm] = cm if arm not in conf else conf[arm] + cm
                pr["arm"], pr["fold"], pr["seed"] = arm, f, s
                preds.append(pr)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False, encoding="utf-8")
    hashes = sorted(runs["git_hash"].unique())

    metrics = ["clip_macro_f1", "clip_top1", "best_clip_macro_f1", "window_top1",
               "train_acc_window", "gap_window"]
    fm = runs.groupby(["arm", "fold"])[metrics + ["extra_clips", "extra_dropped"]].mean()
    per_fold = fm.loc["A"].join(fm.loc["B"], lsuffix="_A", rsuffix="_B")
    per_fold["diff_macro_f1"] = per_fold["clip_macro_f1_B"] - per_fold["clip_macro_f1_A"]
    per_fold["diff_top1"] = per_fold["clip_top1_B"] - per_fold["clip_top1_A"]
    per_fold.to_csv(out / "per_fold_seed_mean.csv", encoding="utf-8")
    d = per_fold["diff_macro_f1"]
    md, sd = float(d.mean()), float(d.std(ddof=1))
    better, worse = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    if better >= a.min_folds and md > sd:
        verdict = "GAIN"
    elif worse >= a.min_folds and -md > sd:
        verdict = "WORSE"
    else:
        verdict = "NOT WORSE (no clear gain)" if md >= -sd else "WORSE"
    seed_sd = runs.groupby(["arm", "fold"])["clip_macro_f1"].std(ddof=1)

    pc = pd.concat(pcs)
    pc = pc[pc["support"] > 0]
    cls = pc.groupby(["class", "arm"])["f1"].agg(["mean", "std", "count"]).unstack("arm")
    cls.columns = [f"{s}_{arm}" for s, arm in cls.columns]
    cls["diff"] = cls["mean_B"] - cls["mean_A"]
    cls = cls.round(4)
    cls.to_csv(out / "per_class_f1.csv", encoding="utf-8")
    for arm in ("A", "B"):
        pd.DataFrame(conf[arm], index=classes, columns=classes).to_csv(
            out / f"confusion_summed_{arm}.csv", encoding="utf-8")
    pr = pd.concat(preds)
    pr.to_csv(out / "predictions_val_last_all.csv", index=False, encoding="utf-8")

    pt, pp = a.pair
    pe = pr[(pr["true"] == pt) & (pr["pred"] == pp)]
    pair_tab = pe.groupby(["arm", "fold"]).size().unstack("fold").reindex(
        index=["A", "B"], columns=a.folds).fillna(0).astype(int)
    pair_tab["total"] = pair_tab.sum(axis=1)
    pair_tab.to_csv(out / f"errors_{pt}_to_{pp}.csv", encoding="utf-8")
    ff = a.focus_fold
    focus = runs[runs["fold"] == ff][["arm", "seed", "clip_top1", "clip_macro_f1",
                                       "window_top1", "gap_window", "extra_clips",
                                       "extra_dropped"]]
    fp = pr[pr["fold"] == ff]
    wrong = fp[fp["true"] != fp["pred"]].groupby(["arm", "seed"])["clip"].apply(
        lambda s: sorted(c.split("/")[1] for c in s)).to_dict()
    fpc = pc[pc["fold"] == ff].groupby(["class", "arm"])["f1"].mean().unstack("arm").round(3)

    summary = {"arms": dict(zip("AB", a.names)), "folds": a.folds, "seeds": a.seeds,
               "git_hashes": hashes, "metric": "last-epoch clip macro-F1, mean of seeds per fold",
               "per_fold_diff": d.round(4).to_dict(), "mean_diff": round(md, 4),
               "sd_diff": round(sd, 4), "folds_better": better, "folds_worse": worse,
               "verdict": verdict,
               "mean_A": float(per_fold["clip_macro_f1_A"].mean()),
               "sd_A": float(per_fold["clip_macro_f1_A"].std(ddof=1)),
               "mean_B": float(per_fold["clip_macro_f1_B"].mean()),
               "sd_B": float(per_fold["clip_macro_f1_B"].std(ddof=1)),
               "seed_sd_mean": float(seed_sd.mean()),
               f"errors_{pt}_to_{pp}": {"A": int(pair_tab.loc["A", "total"]),
                                         "B": int(pair_tab.loc["B", "total"]),
                                         "clips": sorted(set(pe["clip"]))},
               "focus_fold": ff, "focus_wrong_clips": {f"{k[0]}_s{k[1]}": v
                                                       for k, v in wrong.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    print(f"git: {hashes}; A = {a.names[0]}, B = {a.names[1]}\n")
    print(runs[["arm", "fold", "seed", "clip_macro_f1", "clip_top1", "window_top1", "gap_window",
                "extra_clips", "extra_dropped"]].round(4).to_string(index=False))
    print("\nper fold (seed mean):")
    print(per_fold[["clip_macro_f1_A", "clip_macro_f1_B", "diff_macro_f1", "clip_top1_A",
                    "clip_top1_B", "gap_window_A", "gap_window_B", "extra_clips_B"]]
          .round(4).to_string())
    print(f"\nmean A {summary['mean_A']:.4f} +/- {summary['sd_A']:.4f} | mean B "
          f"{summary['mean_B']:.4f} +/- {summary['sd_B']:.4f} | diff {md:+.4f} (sd {sd:.4f}), "
          f"better {better}/5, worse {worse}/5 -> {verdict}; seed sd (mean) "
          f"{summary['seed_sd_mean']:.4f}")
    print("\nper-class F1 (mean over folds x seeds):\n" + cls.to_string())
    print(f"\nfocus classes: " + "; ".join(
        f"{c} {cls.loc[c, 'mean_A']:.3f} -> {cls.loc[c, 'mean_B']:.3f}" for c in FOCUS_CLASSES
        if c in cls.index))
    print(f"\n{pt} -> {pp} errors (val clips, summed over seeds):\n" + pair_tab.to_string())
    print(f"\nfold {ff}:\n" + focus.round(4).to_string(index=False))
    print(fpc.to_string())
    for k, v in summary["focus_wrong_clips"].items():
        print(f"  wrong {k}: {v}")


if __name__ == "__main__":
    main()
