"""Stage 6 prediction-time options on the existing A2 SGKF runs (inference only, CPU; no training;
the test set is never read: each run's own val fold only, test overlap asserted in load_run).

On A2's 328 val clips (5 folds x 2 seeds, last.pt), four ways to turn window logits into a clip
prediction:
  a  current: windows at the training stride (15 frames at 30 fps), clip = mean of window logits
     (must reproduce each run's predictions_val_last.csv exactly; asserted)
  b  every window: stride --dense-stride (default 1 = a window starting at every frame),
     clip = mean of window logits
  c  b + mirror TTA: each window's logits = mean of the window and its left/right mirror
     (mirrored exactly as training mirrors a window)
  d  c + seed ensemble: window logits also averaged over the seed-0 and seed-1 model of the
     same fold (one prediction per clip instead of one per seed)

Rule (fixed before running, Rimsha 2026-11-21): adopt the simplest of b < c < d whose pooled
macro-F1 >= a + 0.01, no class F1 drop > 0.05 vs a, and non-deadlift windows AND non-deadlift
clips called deadlift <= 2.0 %; otherwise keep a.

Window logits are cached per run in workdir/research/tta_a2/ (a rerun reuses them).

  python scripts/eval_tta.py --out results/stage_6_sgkf_split/tta --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from compare_sgkf import boot_ci, macro_f1  # noqa: E402
from eval_fix_windows import load_run  # noqa: E402
from src.research.dataset_v2 import WindowDataset  # noqa: E402
from src.research.metrics import aggregate_clips  # noqa: E402
from src.research.preprocess import mirror  # noqa: E402

D = "results/stage_6_sgkf_split"
PREFIX = "s6_sgkf_a2"
SEEDS, FOLDS = (0, 1), range(5)
CACHE = REPO / "workdir/research/tta_a2"
OPTIONS = ["a", "b", "c", "d"]                      # simplest first
DESC = {"a": "current (stride 15, mean of window logits)", "b": "every window",
        "c": "every window + mirror TTA", "d": "every window + mirror TTA + 2-seed ensemble"}
# the 12 deadlift error clips from the stage 6 diagnosis (8 false deadlifts, 4 missed deadlifts)
ERROR_CLIPS = ["barbell biceps curl_41", "new_curl_db_side_01", "squat_18", "squat_19",
               "tricep dips_3", "tricep dips_4", "tricep pushdown_32", "tricep pushdown_33",
               "deadlift_15", "deadlift_16", "deadlift_18", "deadlift_24"]
RULE_GAIN, RULE_DROP, RULE_FP = 0.01, 0.05, 2.0


def mirror_batch(x: torch.Tensor, layout) -> torch.Tensor:
    """Model input (N, 3 branches, 4 = xyz + mask, T, V, 1) -> its left/right mirror: the same
    transform WindowDataset applies to a training window (preprocess.mirror on the xyz of every
    branch, masks permuted with the joints)."""
    y = x.clone()
    xyz = x[:, :, :3, :, :, 0].permute(0, 1, 3, 4, 2).numpy()          # (N, 3, T, V, 3)
    y[:, :, :3, :, :, 0] = torch.from_numpy(np.ascontiguousarray(mirror(xyz, layout))).permute(0, 1, 4, 2, 3)
    m = x[:, :, 3, :, :, 0]                                              # (N, 3, T, V)
    y[:, :, 3, :, :, 0] = m[..., torch.as_tensor(np.asarray(layout.mirror_perm))]
    return y


@torch.no_grad()
def window_logits(net, ds, layout, device=torch.device("cpu"), batch=256):
    """Logits of every window of ds, plain and mirrored (mirror built on CPU, then moved)."""
    plain, mirr = [], []
    for x, _, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
        x = x.float()
        plain.append(net(x.to(device))[0].cpu().numpy())
        mirr.append(net(mirror_batch(x, layout).to(device))[0].cpu().numpy())
    return np.concatenate(plain), np.concatenate(mirr)


def run_logits(seed, fold, stride, man, device):
    f = CACHE / f"s{seed}_f{fold}_stride{stride}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    r = load_run(REPO / "workdir/research" / f"{PREFIX}_s{seed}_f{fold}", man, device)
    a = r["args"]
    assert a["seed"] == seed and a["fold"] == fold
    ds = WindowDataset(clips=r["clips"], names=r["val"], labels=r["labels_of"], layout=r["layout"],
                       win=a["win"], stride=stride, max_windows=None, train=False)
    assert not ds.dropped_clips, ds.dropped_clips
    plain, mirr = window_logits(r["net"], ds, r["layout"], device)
    out = {"clip": np.array([ds.names[ci] for ci, _ in ds.items]),
           "start": np.array([s for _, s in ds.items]), "label": np.asarray(ds.labels),
           "plain": plain, "mirror": mirr, "classes": np.array(r["classes"])}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    print(f"  s{seed} f{fold} stride {stride}: {len(ds)} windows", flush=True)
    return out


def option_logits(opt, seed, fold, runs, train_stride, dense):
    """(run dict with clip/label per window, window logits) for one option and fold.
    seed is 0/1 for a-c and "ens" for d."""
    if opt == "a":
        r = runs[(seed, fold, train_stride)]
        return r, r["plain"]
    if opt in ("b", "c"):
        r = runs[(seed, fold, dense)]
        return r, r["plain"] if opt == "b" else (r["plain"] + r["mirror"]) / 2
    r0, r1 = runs[(0, fold, dense)], runs[(1, fold, dense)]
    assert np.array_equal(r0["clip"], r1["clip"]) and np.array_equal(r0["start"], r1["start"])
    return r0, ((r0["plain"] + r0["mirror"]) / 2 + (r1["plain"] + r1["mirror"]) / 2) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dense-stride", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(REPO / f"{D}/manifest_dev_v3.csv", dtype={"subject_id": str}).drop_duplicates("name")
    split = json.loads((REPO / f"{D}/split_dev_sgkf_v3_no_instagram.json").read_text(encoding="utf-8"))
    shared = sorted(n for f in split["folds"] for n in f["val"])
    assert len(shared) == 328 and not set(shared) & set(split["test"])
    train_stride = json.loads((REPO / "workdir/research" / f"{PREFIX}_s0_f0/run_config.json")
                              .read_text(encoding="utf-8"))["args"]["stride"]
    dense = a.dense_stride
    runs = {(s, f, st): run_logits(s, f, st, man, device)
            for s in SEEDS for f in FOLDS for st in sorted({train_stride, dense})}
    classes = list(runs[(0, 0, train_stride)]["classes"])
    assert all(list(r["classes"]) == classes for r in runs.values())
    DL = classes.index("deadlift")

    # ---- clip and window predictions per option
    clip_rows, win_rows = [], []
    for opt in OPTIONS:
        for seed in (["ens"] if opt == "d" else SEEDS):
            for fold in FOLDS:
                r, L = option_logits(opt, seed, fold, runs, train_stride, dense)
                true_w = r["label"]
                win_rows.append(pd.DataFrame({"option": opt, "seed": seed, "clip": r["clip"],
                                              "true": true_w, "pred": L.argmax(1)}))
                ids, cl = aggregate_clips(L, r["clip"])
                lab = dict(zip(r["clip"], true_w))
                clip_rows.append(pd.DataFrame({"option": opt, "seed": seed, "fold": fold, "clip": ids,
                                               "true": [lab[i] for i in ids], "pred": cl.argmax(1)}))
    cp = pd.concat(clip_rows, ignore_index=True)
    wp = pd.concat(win_rows, ignore_index=True)
    for c in ("true", "pred"):
        cp[c] = cp[c].map(lambda k: classes[k])
    assert all(sorted(g["clip"]) == shared for _, g in cp.groupby(["option", "seed"]))

    # (a) must reproduce the predictions written at training time
    for s in SEEDS:
        for f in FOLDS:
            p = pd.read_csv(REPO / "workdir/research" / f"{PREFIX}_s{s}_f{f}/predictions_val_last.csv")
            m = cp[(cp.option == "a") & (cp.seed == s) & (cp.fold == f)].set_index("clip")
            assert len(p) == len(m) and (m.loc[p["clip"], "pred"].values == p["pred"].values).all(), (s, f)
    print("option a reproduces predictions_val_last.csv for all 10 runs")

    # ---- metrics
    rows, pcf, conf = [], {}, {}
    piv = {o: cp[cp.option == o].pivot(index="clip", columns="seed", values="pred").loc[shared]
           for o in OPTIONS}
    truth = cp[cp.option == "a"].drop_duplicates("clip").set_index("clip").loc[shared, "true"].values
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(shared), len(shared)) for _ in range(1000)]

    def mean_f1(o, idx=slice(None)):
        return np.mean([macro_f1(truth[idx], piv[o][s].values[idx]) for s in piv[o].columns])

    for o in OPTIONS:
        g = cp[cp.option == o]
        row = {"option": o, "what": DESC[o]}
        for s in piv[o].columns:
            row[f"macro_f1_{s}"] = round(macro_f1(truth, piv[o][s].values), 4)
            row[f"ci95_{s}"] = [round(v, 4) for v in boot_ci(truth, piv[o][s].values)]
        row["macro_f1"] = round(mean_f1(o), 4)
        row["top1"] = round(float((g.true == g.pred).mean()), 4)
        if o != "a":
            d = [mean_f1(o, i) - mean_f1("a", i) for i in boot]
            row["diff_vs_a"] = round(row["macro_f1"] - mean_f1("a"), 4)
            row["diff_ci95"] = [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]
        pcf[o] = np.mean([f1_score(truth, piv[o][s].values, labels=classes, average=None, zero_division=0)
                          for s in piv[o].columns], axis=0)
        conf[o] = confusion_matrix(g.true, g.pred, labels=classes)
        nd_c = g[g.true != "deadlift"]
        w = wp[wp.option == o]
        nd_w = w[w.true != DL]
        row["deadlift_fp_windows_pct"] = round(100 * float((nd_w.pred == DL).mean()), 2)
        row["deadlift_fp_clips_pct"] = round(100 * float((nd_c.pred == "deadlift").mean()), 2)
        row["deadlift_window_recall_pct"] = round(100 * float((w[w.true == DL].pred == DL).mean()), 2)
        row["errors"] = int((g.true != g.pred).sum())
        row["n_predictions"] = len(g)
        rows.append(row)
    summ = pd.DataFrame(rows).set_index("option")
    per_class = pd.DataFrame(pcf, index=classes).round(3)
    for o in OPTIONS[1:]:
        drop = per_class[o] - per_class["a"]
        summ.loc[o, "largest_class_drop"] = f"{drop.idxmin()} {drop.min():+.3f}"
        ok_f1 = summ.loc[o, "macro_f1"] >= summ.loc["a", "macro_f1"] + RULE_GAIN - 1e-9
        ok_cls = drop.min() >= -RULE_DROP - 1e-9
        ok_fp = (summ.loc[o, "deadlift_fp_windows_pct"] <= RULE_FP
                 and summ.loc[o, "deadlift_fp_clips_pct"] <= RULE_FP)
        fails = [n for n, ok in (("macro-F1", ok_f1), ("class", ok_cls), ("FP", ok_fp)) if not ok]
        summ.loc[o, "rule"] = "PASS" if not fails else "FAIL (" + ", ".join(fails) + ")"
    passing = [o for o in OPTIONS[1:] if summ.loc[o, "rule"] == "PASS"]
    decision = f"adopt {passing[0]} ({DESC[passing[0]]})" if passing else "keep a (current)"

    # ---- the 12 error clips
    full = {}
    for b in ERROR_CLIPS:
        hit = [n for n in shared if n.split("/", 1)[1] == b]
        assert len(hit) == 1, (b, hit)
        full[hit[0]] = b
    wdl = (wp.assign(dl=wp.pred == DL).groupby(["option", "seed", "clip"]).dl.mean() * 100).round(0)
    err = []
    for n in full:
        t = truth[shared.index(n)]
        row = {"clip": full[n], "class": t}
        for o in OPTIONS:
            for s in piv[o].columns:
                row[f"{o}_{s}"] = f"{piv[o].loc[n, s]} ({wdl[(o, s, n)]:.0f}% DL)"
        err.append(row)
    err = pd.DataFrame(err)

    # ---- write
    summ.to_csv(out / "summary.csv")
    per_class.to_csv(out / "per_class_f1.csv")
    for o in OPTIONS:
        pd.DataFrame(conf[o], index=classes, columns=classes).to_csv(out / f"confusion_{o}.csv")
    cp.to_csv(out / "predictions_clips.csv", index=False)
    err.to_csv(out / "error_clips.csv", index=False)
    (out / "summary.json").write_text(json.dumps(
        {"dense_stride": dense, "train_stride": train_stride, "shared_clips": len(shared),
         "rule": f"simplest of b<c<d with macro-F1 >= a + {RULE_GAIN}, no class drop > {RULE_DROP}, "
                 f"deadlift FP windows and clips <= {RULE_FP}%",
         "decision": decision,
         "summary": json.loads(summ.to_json(orient="index"))}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print("\n" + summ.to_string())
    print("\nper-class F1 (mean of seeds; d = ensemble):\n" + per_class.to_string())
    for o in OPTIONS:
        print(f"\nconfusion {o} (rows true, cols pred; a-c summed over 2 seeds, d one set):\n"
              + pd.DataFrame(conf[o], index=classes, columns=classes).to_string())
    print("\n12 error clips:\n" + err.to_string(index=False))
    print(f"\nRULE: {decision}")


if __name__ == "__main__":
    main()
