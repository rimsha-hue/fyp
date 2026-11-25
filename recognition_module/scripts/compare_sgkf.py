"""Compare two arms whose val sets differ (Stage 6: A2 vs A3 on the SGKF folds).

Each arm is scored (a) on its own val clips and (b) on the SHARED clips = clips that are
in the val sets of both arms (same fold in both, since the folds are the same). Metric:
last-epoch clip predictions (predictions_val_last.csv).

- pooled: out-of-fold predictions of all 5 folds (each clip once per seed); macro-F1 over
  the classes present in y_true; 95% CI = bootstrap over clips (1000 resamples, seed 0);
  reported per seed and as the mean of the seeds.
- paired diff (shared clips): same bootstrap indices for both arms -> CI of B - A.
- fold: per-fold macro-F1, seed mean; mean +/- sd over the 5 folds.
- per-class F1 (pooled, mean of seeds), confusion matrices (summed over seeds).
- gap: last-epoch train accuracy (windows) - val window top-1, mean of runs.
Rule (Rimsha, fixed before the runs): keep B if shared-clip pooled macro-F1 (seed mean)
>= A - 0.005 AND no class drops by > 0.05 F1 on the shared clips.

  python scripts/compare_sgkf.py --a "workdir/research/s6_sgkf_a2_s{seed}_f{fold}" \
      --b "workdir/research/s6_sgkf_a3_s{seed}_f{fold}" --names A2 A3 \
      --out results/stage_6_sgkf_split/a3_vs_a2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

REPO = Path(__file__).resolve().parents[1]


def macro_f1(t, p):
    return f1_score(t, p, labels=sorted(set(t)), average="macro", zero_division=0)


def boot_ci(t, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    t, p = np.asarray(t), np.asarray(p)
    v = [macro_f1(t[i], p[i]) for i in (rng.integers(0, len(t), len(t)) for _ in range(n))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def load(pattern, folds, seeds, arm):
    preds, runs = [], []
    for s in seeds:
        for f in folds:
            d = REPO / pattern.format(seed=s, fold=f)
            p = pd.read_csv(d / "predictions_val_last.csv").assign(arm=arm, seed=s, fold=f)
            log = pd.read_csv(d / "train_log.csv").iloc[-1]
            win = json.loads((d / "metrics_val_last_window.json").read_text(encoding="utf-8"))
            runs.append({"arm": arm, "seed": s, "fold": f, "val_clips": len(p),
                         "clip_macro_f1": macro_f1(p.true, p.pred),
                         "clip_top1": float((p.true == p.pred).mean()),
                         "train_acc_window": float(log.train_acc), "window_top1": win["top1"],
                         "gap_window": float(log.train_acc) - win["top1"]})
            preds.append(p)
    return pd.concat(preds), pd.DataFrame(runs)


def per_class(p):
    cls = sorted(set(p.true))
    return pd.Series(f1_score(p.true, p.pred, labels=cls, average=None, zero_division=0), cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    A, B = a.names
    pa, ra = load(a.a, a.folds, a.seeds, A)
    pb, rb = load(a.b, a.folds, a.seeds, B)
    runs = pd.concat([ra, rb])
    runs.round(4).to_csv(out / "runs.csv", index=False)
    preds = pd.concat([pa, pb])
    preds.to_csv(out / "predictions_val_last_all.csv", index=False)

    key = ["clip", "fold"]
    shared = (pa[key].drop_duplicates().merge(pb[key].drop_duplicates(), on=key))
    preds["shared"] = preds.set_index(key).index.isin(shared.set_index(key).index)
    print(f"val clips: {A} {pa['clip'].nunique()}, {B} {pb['clip'].nunique()}, shared {len(shared)}")
    summ = {"arms": {"A": A, "B": B}, "shared_clips": len(shared),
            "metric": "last-epoch clip predictions; macro-F1 over classes present in y_true"}

    # pooled per seed
    pooled = []
    for scope in ["own", "shared"]:
        for arm in [A, B]:
            for s in a.seeds:
                p = preds[(preds.arm == arm) & (preds.seed == s)]
                if scope == "shared":
                    p = p[p.shared]
                pooled.append({"scope": scope, "arm": arm, "seed": s, "n": len(p),
                               "macro_f1": macro_f1(p.true, p.pred),
                               "macro_f1_ci95": boot_ci(p.true, p.pred),
                               "top1": float((p.true == p.pred).mean())})
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(out / "pooled.csv", index=False)
    print("\npooled out-of-fold (per seed):")
    print(pooled.round(4).to_string(index=False))
    pm = pooled.groupby(["scope", "arm"])[["macro_f1", "top1"]].mean()
    print("\npooled, mean of seeds:\n" + pm.round(4).to_string())

    # paired bootstrap of the difference on shared clips
    rng = np.random.default_rng(0)
    diffs = []
    sh = {(arm, s): preds[(preds.arm == arm) & (preds.seed == s) & preds.shared]
          .sort_values(key).reset_index(drop=True) for arm in [A, B] for s in a.seeds}
    n = len(shared)
    for _ in range(1000):
        i = rng.integers(0, n, n)
        d = np.mean([macro_f1(sh[(B, s)].true.values[i], sh[(B, s)].pred.values[i])
                     - macro_f1(sh[(A, s)].true.values[i], sh[(A, s)].pred.values[i])
                     for s in a.seeds])
        diffs.append(d)
    d_obs = pm.loc[("shared", B), "macro_f1"] - pm.loc[("shared", A), "macro_f1"]
    d_ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    print(f"\nshared clips, {B} - {A}: {d_obs:+.4f}, paired bootstrap 95% CI "
          f"[{d_ci[0]:+.4f}, {d_ci[1]:+.4f}]")

    # per fold
    fold_rows = []
    for arm in [A, B]:
        for f in a.folds:
            for scope in ["own", "shared"]:
                v = []
                for s in a.seeds:
                    p = preds[(preds.arm == arm) & (preds.seed == s) & (preds.fold == f)]
                    if scope == "shared":
                        p = p[p.shared]
                    v.append(macro_f1(p.true, p.pred))
                fold_rows.append({"arm": arm, "fold": f, "scope": scope, "macro_f1": np.mean(v)})
    fold = pd.DataFrame(fold_rows).pivot_table(index="fold", columns=["scope", "arm"],
                                               values="macro_f1")
    fold.round(4).to_csv(out / "per_fold_seed_mean.csv")
    print("\nper fold (seed mean macro-F1):\n" + fold.round(4).to_string())
    fstat = fold.agg(["mean", "std"])
    print(fstat.round(4).to_string())

    # per class (pooled, mean of seeds)
    pc = {}
    for scope in ["own", "shared"]:
        for arm in [A, B]:
            p = preds[preds.arm == arm]
            if scope == "shared":
                p = p[p.shared]
            pc[(scope, arm)] = pd.concat([per_class(p[p.seed == s]) for s in a.seeds],
                                         axis=1).mean(axis=1)
    pc = pd.DataFrame(pc)
    pc[("shared", "diff")] = pc[("shared", B)] - pc[("shared", A)]
    pc.round(4).to_csv(out / "per_class_f1.csv")
    print("\nper-class F1 (pooled, mean of seeds):\n" + pc.round(3).to_string())

    # confusion (summed over seeds)
    classes = sorted(set(preds.true))
    for scope in ["own", "shared"]:
        for arm in [A, B]:
            p = preds[preds.arm == arm]
            if scope == "shared":
                p = p[p.shared]
            cm = pd.DataFrame(confusion_matrix(p.true, p.pred, labels=classes), classes, classes)
            cm.to_csv(out / f"confusion_{scope}_{arm}.csv")
    ca = pd.read_csv(out / f"confusion_shared_{A}.csv", index_col=0)
    cb = pd.read_csv(out / f"confusion_shared_{B}.csv", index_col=0)
    print(f"\nshared-clip errors (summed over seeds): {A} {int(ca.values.sum() - np.trace(ca.values))}"
          f", {B} {int(cb.values.sum() - np.trace(cb.values))}")
    x = cb - ca
    for r in classes:
        for c in classes:
            if r != c and x.loc[r, c]:
                print(f"  {r} -> {c}: {ca.loc[r, c]} -> {cb.loc[r, c]}")

    gap = runs.groupby("arm")[["train_acc_window", "window_top1", "gap_window"]].mean()
    print("\ntrain-val gap (window, mean of runs):\n" + gap.round(4).to_string())

    # rule
    ma, mb = pm.loc[("shared", A), "macro_f1"], pm.loc[("shared", B), "macro_f1"]
    worst = pc[("shared", "diff")].idxmin()
    c1 = mb >= ma - 0.005
    c2 = pc[("shared", "diff")].min() >= -0.05
    decision = f"keep {B}" if (c1 and c2) else f"keep {A}"
    print(f"\nRULE: shared macro-F1 {B} {mb:.4f} vs {A} {ma:.4f} (need >= {ma - 0.005:.4f}): "
          f"{'pass' if c1 else 'FAIL'}; largest class drop {worst} "
          f"{pc.loc[worst, ('shared', 'diff')]:+.4f} (need >= -0.05): {'pass' if c2 else 'FAIL'}"
          f" -> {decision}")
    summ.update({
        "pooled_mean_of_seeds": {f"{sc}/{arm}": round(float(v), 4)
                                 for (sc, arm), v in pm.macro_f1.items()},
        "pooled_per_seed": pooled.round(4).to_dict("records"),
        "shared_diff": round(float(d_obs), 4), "shared_diff_ci95": d_ci,
        "fold_mean_sd": {f"{sc}/{arm}": [round(float(fstat.loc['mean', (sc, arm)]), 4),
                                         round(float(fstat.loc['std', (sc, arm)]), 4)]
                         for sc, arm in fold.columns},
        "gap_window": gap.round(4).to_dict("index"),
        "rule": {"mean_ok": bool(c1), "class_ok": bool(c2), "worst_class": worst,
                 "worst_diff": round(float(pc.loc[worst, ("shared", "diff")]), 4),
                 "decision": decision}})
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
