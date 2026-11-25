"""Stage 7: score every model arm with the same code on the same 328 A2 clips (validation only; no
training; test set never read).

Arms: efficientgcn (= the Stage 6 A2 runs s6_sgkf_a2), ctrgcn (s7_ctrgcn), stgcn (s7_stgcn),
original (Ali's setup, s7_orig; whole clips, see train_original_sgkf.py), vjepa2 (Stage 8: frozen
V-JEPA 2 ViT-L + attentive probe on the RGB clips, s8_vjepa2; see train_vjepa2_probe.py).

Options, as Stage 6 (scripts/eval_tta.py):
  a  current: windows at stride 15, clip = mean of window logits, each seed on its own
     (original: one whole-clip prediction per seed)
  d  stride-1 windows + mirror averaging + mean of the seed-0 and seed-1 models of the fold
     (original: whole clip + mirrored clip, mean of the 2 seeds)
  vjepa2: a = the authors' evaluation input (2 fixed segments x 3 spatial views), mean of the 3 views'
     logits; d = a + the horizontally flipped input, mean of the 2 seeds (no denser windows: the probe
     reads a fixed number of segments per clip)

Reported per arm and option: pooled macro-F1 (a: per seed + mean of seeds; d: the ensemble) with
bootstrap 95% CI, paired difference vs efficientgcn, top-1, per-class F1, confusion, non-deadlift windows
and clips called deadlift (windows: window arms only), clip errors.

  python scripts/eval_models.py --out results/stage_7_model_comparison --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from compare_sgkf import boot_ci, macro_f1  # noqa: E402
from eval_fix_windows import load_run  # noqa: E402
from eval_tta import option_logits, window_logits  # noqa: E402
from src.research.dataset_v2 import WindowDataset  # noqa: E402
from src.research.metrics import aggregate_clips  # noqa: E402

D = "results/stage_6_sgkf_split"
SEEDS, FOLDS = (0, 1), range(5)
WINDOW_ARMS = {"efficientgcn": ("s6_sgkf_a2", "workdir/research/tta_a2"),   # reuses the Stage 6 cache
               "ctrgcn": ("s7_ctrgcn", "workdir/research/s7_logits/ctrgcn"),
               "stgcn": ("s7_stgcn", "workdir/research/s7_logits/stgcn")}
CLIP_ARMS = {"original": "s7_orig", "vjepa2": "s8_vjepa2"}     # one prediction per clip (no windows)
ARMS = ["efficientgcn", "ctrgcn", "stgcn", "original"]
TRAIN_STRIDE, DENSE = 15, 1


def run_logits(prefix, cache, seed, fold, stride, man, device):
    """Window logits (plain + mirrored) of one run; same file format as eval_tta's cache."""
    f = REPO / cache / f"s{seed}_f{fold}_stride{stride}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    r = load_run(REPO / "workdir/research" / f"{prefix}_s{seed}_f{fold}", man, device)
    a = r["args"]
    assert a["seed"] == seed and a["fold"] == fold
    ds = WindowDataset(clips=r["clips"], names=r["val"], labels=r["labels_of"], layout=r["layout"],
                       win=a["win"], stride=stride, max_windows=None, train=False)
    assert not ds.dropped_clips, ds.dropped_clips
    plain, mirr = window_logits(r["net"], ds, r["layout"], device)
    out = {"clip": np.array([ds.names[ci] for ci, _ in ds.items]),
           "start": np.array([s for _, s in ds.items]), "label": np.asarray(ds.labels),
           "plain": plain, "mirror": mirr, "classes": np.array(r["classes"])}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    print(f"  {prefix} s{seed} f{fold} stride {stride}: {len(ds)} windows", flush=True)
    return out


def window_arm(arm, man, device):
    prefix, cache = WINDOW_ARMS[arm]
    runs = {(s, f, st): run_logits(prefix, cache, s, f, st, man, device)
            for s in SEEDS for f in FOLDS for st in (TRAIN_STRIDE, DENSE)}
    classes = list(runs[(0, 0, TRAIN_STRIDE)]["classes"])
    clips, wins = [], []
    for opt, seeds in (("a", SEEDS), ("d", ["ens"])):
        for seed in seeds:
            for fold in FOLDS:
                r, L = option_logits(opt, seed, fold, runs, TRAIN_STRIDE, DENSE)
                wins.append(pd.DataFrame({"option": opt, "seed": seed, "true": r["label"],
                                          "pred": L.argmax(1)}))
                ids, cl = aggregate_clips(L, r["clip"])
                lab = dict(zip(r["clip"], r["label"]))
                clips.append(pd.DataFrame({"option": opt, "seed": seed, "clip": ids,
                                           "true": [lab[i] for i in ids], "pred": cl.argmax(1)}))
    return classes, pd.concat(clips, ignore_index=True), pd.concat(wins, ignore_index=True)


def clip_arm(prefix):
    """Arms with one prediction per clip. plain / mirror are (N, C) logits, or (N, views, C) for vjepa2
    (spatial views averaged first, as the other arms average windows)."""
    z = {(s, f): np.load(REPO / "workdir/research" / f"{prefix}_s{s}_f{f}" / "val_logits_last.npz")
         for s in SEEDS for f in FOLDS}
    classes = list(z[(0, 0)]["classes"])

    def lg(r, k):
        return r[k].mean(1) if r[k].ndim == 3 else r[k]
    clips = []
    for f in FOLDS:
        for s in SEEDS:
            r = z[(s, f)]
            clips.append(pd.DataFrame({"option": "a", "seed": s, "clip": r["clip"], "true": r["label"],
                                       "pred": lg(r, "plain").argmax(1)}))
        r0, r1 = z[(0, f)], z[(1, f)]
        assert np.array_equal(r0["clip"], r1["clip"])
        L = ((lg(r0, "plain") + lg(r0, "mirror")) / 2 + (lg(r1, "plain") + lg(r1, "mirror")) / 2) / 2
        clips.append(pd.DataFrame({"option": "d", "seed": "ens", "clip": r0["clip"], "true": r0["label"],
                                   "pred": L.argmax(1)}))
    return classes, pd.concat(clips, ignore_index=True), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    man = pd.read_csv(REPO / f"{D}/manifest_dev_v3.csv", dtype={"subject_id": str}).drop_duplicates("name")
    split = json.loads((REPO / f"{D}/split_dev_sgkf_v3_no_instagram.json").read_text(encoding="utf-8"))
    shared = sorted(n for f in split["folds"] for n in f["val"])
    assert len(shared) == 328 and not set(shared) & set(split["test"])

    res, classes = {}, None
    for arm in a.arms:
        cl, cp, wp = clip_arm(CLIP_ARMS[arm]) if arm in CLIP_ARMS else window_arm(arm, man, device)
        assert classes is None or cl == classes
        classes = cl
        cp["true"] = cp["true"].map(lambda k: classes[k])
        cp["pred"] = cp["pred"].map(lambda k: classes[k])
        assert all(sorted(g["clip"]) == shared for _, g in cp.groupby(["option", "seed"])), arm
        res[arm] = (cp, wp)
    DL = classes.index("deadlift")
    truth = (res[a.arms[0]][0].query("option == 'a'").drop_duplicates("clip").set_index("clip")
             .loc[shared, "true"].values)
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(shared), len(shared)) for _ in range(1000)]

    def piv(arm, opt):
        cp = res[arm][0]
        return cp[cp.option == opt].pivot(index="clip", columns="seed", values="pred").loc[shared]

    def mean_f1(p, idx=slice(None)):
        return np.mean([macro_f1(truth[idx], p[s].values[idx]) for s in p.columns])

    rows, pcf = [], {}
    for arm in a.arms:
        for opt in ("a", "d"):
            p = piv(arm, opt)
            row = {"arm": arm, "option": opt}
            for s in p.columns:
                row[f"macro_f1_{s}"] = round(macro_f1(truth, p[s].values), 4)
                row[f"ci95_{s}"] = [round(v, 4) for v in boot_ci(truth, p[s].values)]
            row["macro_f1"] = round(mean_f1(p), 4)
            row["top1"] = round(float(np.mean([(p[s].values == truth).mean() for s in p.columns])), 4)
            if arm != "efficientgcn" and "efficientgcn" in a.arms:
                ref = piv("efficientgcn", opt)
                d = [mean_f1(p, i) - mean_f1(ref, i) for i in boot]
                row["diff_vs_efficientgcn"] = round(row["macro_f1"] - mean_f1(ref), 4)
                row["diff_ci95"] = [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]
                if opt == "a":                     # also against the adopted EfficientGCN option (d)
                    ref = piv("efficientgcn", "d")
                    d = [mean_f1(p, i) - mean_f1(ref, i) for i in boot]
                    row["diff_vs_efficientgcn_d"] = round(row["macro_f1"] - mean_f1(ref), 4)
                    row["diff_vs_efficientgcn_d_ci95"] = [round(float(np.percentile(d, q)), 4)
                                                          for q in (2.5, 97.5)]
            nd = truth != "deadlift"
            row["deadlift_fp_clips_pct"] = round(100 * float(np.mean([(p[s].values[nd] == "deadlift").mean()
                                                                       for s in p.columns])), 2)
            wp = res[arm][1]
            if wp is not None:
                w = wp[wp.option == opt]
                row["deadlift_fp_windows_pct"] = round(100 * float((w[w.true != DL].pred == DL).mean()), 2)
            row["errors_per_seed"] = round(float(np.mean([(p[s].values != truth).sum() for s in p.columns])), 1)
            pcf[f"{arm}_{opt}"] = np.mean([f1_score(truth, p[s].values, labels=classes, average=None,
                                                    zero_division=0) for s in p.columns], axis=0)
            g = res[arm][0][res[arm][0].option == opt]
            pd.DataFrame(confusion_matrix(g.true, g.pred, labels=classes), index=classes,
                         columns=classes).to_csv(out / f"confusion_{arm}_{opt}.csv")
            rows.append(row)
    summ = pd.DataFrame(rows)
    per_class = pd.DataFrame(pcf, index=classes).round(3)
    summ.to_csv(out / "summary.csv", index=False)
    per_class.to_csv(out / "per_class_f1.csv")
    pd.concat([res[arm][0].assign(arm=arm) for arm in a.arms]).to_csv(out / "predictions_clips.csv",
                                                                      index=False)
    (out / "summary.json").write_text(summ.to_json(orient="records", indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))
    print("\nper-class F1:\n" + per_class.to_string())


if __name__ == "__main__":
    main()
