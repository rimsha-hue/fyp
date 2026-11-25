"""Stage 6 fixes: window-level deadlift false positives (inference only, CPU; test set not read).

For each arm, loads last.pt of every run (2 seeds x 5 folds) and predicts every val window.
The DataConfig is rebuilt from that run's run_config.json and must give the same cache key as
at training time (so quality-gate runs are scored with the gate on).

Deadlift FP rate = % of non-deadlift windows on the shared clips (A2's 328 val clips) that are
predicted deadlift, pooled over both seeds and all folds.

  python scripts/eval_fix_windows.py --arms A2=s6_sgkf_a2 A3=s6_sgkf_a3 qgate=s6_fix_qgate \
      --out results/stage_6_sgkf_split/fixes/windows
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import model as models  # noqa: E402
from src.research import models as research_models  # noqa: E402
from src.research.dataset_v2 import DataConfig, WindowDataset, load_or_build  # noqa: E402
from src.research.preprocess import PreprocessConfig  # noqa: E402
from src.research.skeleton_layout import body_graph  # noqa: E402
from src.research.split import classes_from_split  # noqa: E402

D = "results/stage_6_sgkf_split"
SHARED_SPLIT = f"{D}/split_dev_sgkf_v3_no_instagram.json"
TARGETS = ["tricep_dips/tricep dips_3", "tricep_dips/tricep dips_4",
           "tricep_pushdown/tricep pushdown_32", "tricep_pushdown/tricep pushdown_33"]


def load_run(out, man, device):
    """One trained run (folder with run_config.json + last.pt) -> its last-epoch model and its
    val clips, rebuilt with the same DataConfig as at training time (cache key asserted).
    Never reads the test set. Returns a dict: net, clips, val, labels_of, classes, layout, args."""
    rc = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    a = rc["args"]
    split = json.loads((REPO / a["split"]).read_text(encoding="utf-8"))
    assert not a.get("evaluate_test")
    classes = classes_from_split(man, split)
    labels_of = {n: classes.index(c) for n, c in zip(man.name, man["class"]) if c in classes}
    fps_of = dict(zip(man.name, man["effective_fps"]))
    dcfg = DataConfig(a["skeletons_root"], a["source"], a["quality_gate"], a["selection"],
                      PreprocessConfig(include_hands=a["hands"], smoothing=a["smoothing"],
                                       max_gap=a["max_gap"], target_fps=a["fps"]),
                      vis_threshold=rc["data_config"].get("vis_threshold", 0.0),
                      vis_scope=rc["data_config"].get("vis_scope", "lower"))
    assert dcfg.key() == rc["cache_key"], (out, dcfg.key(), rc["cache_key"])
    g = body_graph(include_head=True, include_hands=a["hands"])
    val = split["folds"][a["fold"]]["val"]
    assert not set(val) & set(split["test"])
    clips = load_or_build(val, fps_of, dcfg, REPO, REPO / a["cache_root"], log=lambda *x: None)
    if a.get("model", "efficientgcn") == "efficientgcn":
        cfg = yaml.safe_load(open(REPO / a["config"], encoding="utf-8"))
        net = models.create(cfg["model_type"], **cfg["model_args"],
                            data_shape=[3, 4, a["win"], g.num_node, 1], num_class=len(classes),
                            A=torch.Tensor(g.A), parts=g.parts).to(device)
    else:                                                   # Stage 7 ports
        net = research_models.create(a["model"], len(classes), g).to(device)
    net.load_state_dict(torch.load(out / "last.pt", map_location=device))
    net.eval()
    return {"net": net, "clips": clips, "val": val, "labels_of": labels_of, "classes": classes,
            "layout": g.layout, "args": a}


def run_arm(arm, prefix, man, device):
    rows = []
    for seed in (0, 1):
        for fold in range(5):
            r = load_run(REPO / "workdir/research" / f"{prefix}_s{seed}_f{fold}", man, device)
            a, net, classes = r["args"], r["net"], r["classes"]
            assert a["fold"] == fold and a["seed"] == seed
            ds = WindowDataset(clips=r["clips"], names=r["val"], labels=r["labels_of"],
                               layout=r["layout"], win=a["win"], stride=a["stride"],
                               max_windows=None, train=False)
            probs = []
            with torch.no_grad():
                for x, _, _ in torch.utils.data.DataLoader(ds, batch_size=64):
                    probs.append(torch.softmax(net(x.float().to(device))[0], 1).cpu().numpy())
            probs = np.concatenate(probs)
            dl = classes.index("deadlift")
            for i, (ci, s) in enumerate(ds.items):
                n = ds.names[ci]
                rows.append({"arm": arm, "seed": seed, "fold": fold, "clip": n,
                             "true": classes[int(ds.labels[i])], "start30": s,
                             "pred": classes[probs[i].argmax()],
                             "p_deadlift": round(float(probs[i][dl]), 4)})
            print(f"  {arm} s{seed} f{fold}: {len(ds)} windows", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="name=run_prefix")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(REPO / f"{D}/manifest_dev_v3.csv", dtype={"subject_id": str}).drop_duplicates("name")
    shared = {n for f in json.loads((REPO / SHARED_SPLIT).read_text(encoding="utf-8"))["folds"] for n in f["val"]}
    assert len(shared) == 328
    device = torch.device("cpu")
    for spec in a.arms:
        arm, prefix = spec.split("=")
        f = out / f"windows_{arm}.csv"
        if f.exists():
            print(f"reuse {f.name}")
            continue
        run_arm(arm, prefix, man, device).to_csv(f, index=False)

    w = pd.concat([pd.read_csv(out / f"windows_{s.split('=')[0]}.csv") for s in a.arms])
    w = w[w["clip"].isin(shared)]
    nd = w[w["true"] != "deadlift"]
    summ = nd.groupby("arm").apply(lambda d: pd.Series({
        "nondeadlift_windows": len(d), "called_deadlift": int((d.pred == "deadlift").sum()),
        "deadlift_fp_pct": round(100 * (d.pred == "deadlift").mean(), 2)}), include_groups=False)
    dw = w[w["true"] == "deadlift"]
    summ["deadlift_window_recall_pct"] = dw.groupby("arm").apply(
        lambda d: round(100 * (d.pred == "deadlift").mean(), 2), include_groups=False)
    summ.to_csv(out / "deadlift_fp_summary.csv")
    print("\nshared clips, both seeds:\n" + summ.to_string())
    by_cls = nd.groupby(["true", "arm"]).apply(
        lambda d: round(100 * (d.pred == "deadlift").mean(), 1), include_groups=False).unstack()
    by_cls.to_csv(out / "deadlift_fp_by_true_class.csv")
    print("\n% windows called deadlift, by true class:\n" + by_cls.to_string())
    t = w[w["clip"].isin(TARGETS)].groupby(["clip", "arm", "seed"]).apply(
        lambda d: pd.Series({"windows": len(d), "pct_deadlift": round(100 * (d.pred == "deadlift").mean(), 1),
                             "top_window_pred": d.pred.value_counts().index[0]}), include_groups=False)
    t.to_csv(out / "target_clips_windows.csv")
    print("\ntarget clips (window level):\n" + t.to_string())


if __name__ == "__main__":
    main()
