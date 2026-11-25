"""Honest training/evaluation for EfficientGCN on the subject-grouped split.

- data: v2 skeletons -> quality gate -> body-only layout -> 30 fps -> windows
- model: EfficientGCN (architecture + optimiser from configs/3001.yaml)
- classes: those of the split (dev clips), not of the whole manifest
- clip level: mean of the window LOGITS per clip; window level logged separately
- val macro-F1 over the classes present in the fold's val set (missing classes
  are logged for every fold)
- selection: best VALIDATION clip-level macro-F1 of the chosen fold; best.pt and
  last.pt (last epoch) are both saved and both evaluated on val
- test: only with --evaluate-test, through TestSetGuard (evaluated once)
- imbalance: exactly one method (--imbalance), counts from the fold's train part
All outputs UTF-8 in --out; training runs on --device (default cuda:0).

  python scripts/train_research.py --manifest results/stage_1_split/manifest.csv \
      --split results/stage_1_split/split.json --fold 0 --out results/stage_2_baseline/fold0
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import model as models  # noqa: E402
from src.research.dataset_v2 import AugConfig, DataConfig, WindowDataset, load_or_build  # noqa: E402
from src.research.imbalance import METHODS, make_criterion_and_sampler  # noqa: E402
from src.research import models as research_models  # noqa: E402
from src.research.metrics import aggregate_clips, summarise  # noqa: E402
from src.research.preprocess import PreprocessConfig  # noqa: E402
from src.research.skeleton_layout import body_graph  # noqa: E402
from src.research.split import (TestSetGuard, classes_from_split, classes_missing,  # noqa: E402
                                select_extra_train)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cap_person_windows(ds, subj_of, cap):
    """Keep at most `cap` training windows per (person, class), evenly spaced over that
    person's windows in dataset order (clips sorted by name, windows in time order), so
    every clip of the person keeps some windows. Deterministic; val is never touched."""
    groups = {}
    for i, (ci, _) in enumerate(ds.items):
        groups.setdefault((subj_of[ds.names[ci]], int(ds.labels[i])), []).append(i)
    keep, capped = [], {}
    for (subj, lab), idx in groups.items():
        if len(idx) > cap:
            idx = [idx[k] for k in np.linspace(0, len(idx) - 1, cap).round().astype(int)]
            capped[f"{subj}/{lab}"] = len(groups[(subj, lab)])
        keep += idx
    keep = sorted(keep)
    before = len(ds.items)
    ds.items = [ds.items[i] for i in keep]
    ds.labels = ds.labels[keep]
    ds.clip_of_item = ds.clip_of_item[keep]
    return {"cap": cap, "before": before, "after": len(ds.items), "capped": capped}


def all_dev_fold(split: dict) -> dict:
    """Final-model data: every dev clip of the split as training data, empty val. The folds' val
    lists must partition the dev pool, and no test clip may appear (the test list is only used
    for this check)."""
    dev = sorted({n for f in split["folds"] for n in f["train"] + f["val"]})
    assert sorted(n for f in split["folds"] for n in f["val"]) == dev, "val folds do not cover dev"
    assert not set(dev) & set(split["test"]), "test clip in dev pool"
    return {"train": dev, "val": []}


@torch.no_grad()
def predict(net, ds, device, batch=64):
    """Returns clip ids, clip logits (mean of window logits), mean window loss,
    window logits and window labels."""
    net.eval()
    logits_all, losses = [], []
    for x, y, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
        logits, _ = net(x.to(device).float())
        logits_all.append(logits.cpu())
        losses.append(torch.nn.functional.cross_entropy(logits, y.to(device),
                                                        reduction="sum").item())
    wl = torch.cat(logits_all).numpy()
    ids, clip_logits = aggregate_clips(wl, ds.clip_of_item)
    return ids, clip_logits, sum(losses) / max(len(ds), 1), wl, np.asarray(ds.labels)


def clip_scores(names, labels_of, ids, clip_logits):
    """Clip-level (top1, macro-F1 over the classes present); no window = error."""
    from sklearn.metrics import f1_score
    pred_of = dict(zip(ids, clip_logits.argmax(1)))
    yv = np.array([labels_of[n] for n in names])
    pv = np.array([pred_of.get(i, -1) for i in range(len(names))])
    return float((yv == pv).mean()), float(f1_score(yv, pv, labels=sorted(set(yv)),
                                                    average="macro", zero_division=0))


def write_window_eval(out, tag, ds, subj_of, win_logits, win_labels, classes):
    """Window-level metrics (each window scored alone; bootstrap by subject)."""
    groups = [subj_of.get(ds.names[c]) or ds.names[c] for c in ds.clip_of_item]
    m = summarise(win_labels, win_logits.argmax(1), len(classes), groups,
                  macro_over="present")
    for pc in m["per_class"]:
        pc["class"] = classes[pc["class"]]
    m["classes_absent"] = [classes[c] for c in m["classes_absent"]]
    (out / f"metrics_{tag}.json").write_text(json.dumps(
        {k: v for k, v in m.items() if k not in ("per_class", "confusion")} |
        {"n_eval": m["n"], "level": "window"}, indent=2), encoding="utf-8")
    pd.DataFrame(m["per_class"]).to_csv(out / f"per_class_{tag}.csv", index=False,
                                        encoding="utf-8")
    return m


def write_eval(out, tag, names, labels_of, subj_of, ids, clip_logits, classes):
    """Clip-level metrics over ALL clips of the set (clip score = mean of window
    logits): a clip without any usable window gets prediction -1 and counts as
    an error (never silently dropped). Macro-F1 over the classes present."""
    pred_of = dict(zip(ids, clip_logits.argmax(1)))
    all_ids = np.arange(len(names))
    y_true = np.array([labels_of[names[i]] for i in all_ids])
    y_pred = np.array([pred_of.get(i, -1) for i in all_ids])
    ids = all_ids
    groups = [subj_of.get(names[i]) or names[i] for i in ids]
    m = summarise(y_true, y_pred, len(classes), groups, macro_over="present")
    m["classes_absent"] = [classes[c] for c in m["classes_absent"]]
    m["clips_without_windows"] = [names[i] for i in all_ids if i not in pred_of]
    for pc in m["per_class"]:
        pc["class"] = classes[pc["class"]]
    (out / f"metrics_{tag}.json").write_text(json.dumps(
        {k: v for k, v in m.items() if k not in ("per_class", "confusion")} |
        {"n_eval": m["n"], "level": "clip", "clip_score": "mean of window logits",
         "note": "clips without windows count as errors"}, indent=2), encoding="utf-8")
    pd.DataFrame(m["per_class"]).to_csv(out / f"per_class_{tag}.csv", index=False,
                                        encoding="utf-8")
    np.save(out / f"confusion_{tag}.npy", np.array(m["confusion"]))
    pd.DataFrame({"clip": [names[i] for i in ids], "true": [classes[t] for t in y_true],
                  "pred": [classes[p] if p >= 0 else "NO_WINDOW" for p in y_pred]}).to_csv(
        out / f"predictions_{tag}.csv", index=False, encoding="utf-8")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skeletons-root", default="data/processed/skeletons_v2")
    ap.add_argument("--cache-root", default="data/processed/cache_research")
    ap.add_argument("--source", choices=["world", "image"], default="world")
    ap.add_argument("--selection", choices=["pose0", "tracks"], default="pose0",
                    help="person per frame: MediaPipe pose[0] (baseline) or clip-level track")
    ap.add_argument("--quality-gate", action="store_true",
                    help="ablation: mask implausible frames/joints (default off = baseline)")
    ap.add_argument("--hands", action="store_true")
    ap.add_argument("--smoothing", default="savgol", choices=["none", "savgol", "one_euro"])
    ap.add_argument("--max-gap", type=int, default=5)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--win", type=int, default=60)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--max-windows", type=int, default=20)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--imbalance", choices=METHODS, default="none")
    # ablation flags; every default keeps the reference behaviour
    # NOTE: "A2".."A6" below are old plan labels (= plan-A2..plan-A6); ledger A2 = Stage 4 baseline
    ap.add_argument("--joint-noise", type=float, default=0.0,
                    help="A2: std of joint noise (normalised units), training only")
    ap.add_argument("--joint-drop", type=float, default=0.0,
                    help="A2: per-frame joint dropout probability, training only")
    ap.add_argument("--rotate-deg", type=float, default=0.0,
                    help="A3: random rotation about the vertical axis, +/- degrees")
    ap.add_argument("--scale-aug", type=float, default=0.0,
                    help="A3: random scale in [1-s, 1+s]")
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="A4: override the config's SGD weight decay")
    ap.add_argument("--drop-prob", type=float, default=None,
                    help="A5: override the config's model drop_prob")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="A6: label smoothing of the cross-entropy loss")
    ap.add_argument("--extra-train", default="",
                    help="manifest of extra clips added to the TRAIN part of the fold only "
                         "(never val/test; clips of a person in this fold's val are dropped); "
                         "default off")
    ap.add_argument("--extra-skeletons-root", default="data/processed/skeletons_v2_new_clips")
    ap.add_argument("--cap-person-windows", type=int, default=0,
                    help="cap TRAINING windows per (person, class) at this many, evenly spaced "
                         "over that person's windows (after the per-clip cap); 0 = off")
    ap.add_argument("--vis-threshold", type=float, default=0.0,
                    help="hide joints with MediaPipe visibility below this (0 + masked in "
                         "joint/velocity/bone inputs; train AND val/test); 0 = off")
    ap.add_argument("--lower-drop-p", type=float, default=0.0,
                    help="training only: for windows of --lower-drop-classes, probability of "
                         "zeroing all hip/knee/ankle/foot joints for the whole window; 0 = off")
    ap.add_argument("--lower-drop-classes", nargs="+",
                    default=["barbell_biceps_curl", "tricep_pushdown", "lateral_raise",
                             "chest_fly_machine", "tricep_dips", "pull_up"])
    ap.add_argument("--config", default="configs/3001.yaml")
    ap.add_argument("--model", choices=["efficientgcn", "ctrgcn", "stgcn"], default="efficientgcn",
                    help="efficientgcn = the --config model (default); ctrgcn / stgcn = Stage 7 ports, "
                         "trained with the authors' recipe (src/research/models RECIPES)")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu",
                    help="cpu by default; GPU only when explicitly given (e.g. cuda:0)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--evaluate-test", action="store_true",
                    help="evaluate best.pt ONCE on the held-out test set")
    ap.add_argument("--test-purpose", default="")
    ap.add_argument("--all-dev", action="store_true",
                    help="final model: train on every dev clip of the split (all folds' train + "
                         "val), no validation fold, last.pt only; never reads the test set")
    a = ap.parse_args()
    if a.all_dev and (a.evaluate_test or a.extra_train):
        raise SystemExit("--all-dev cannot be combined with --evaluate-test or --extra-train")

    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    man = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str}).fillna({"subject_id": ""})
    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    classes = classes_from_split(man, split)
    labels_of = {n: classes.index(c) for n, c in zip(man.name, man["class"]) if c in classes}
    missing_val = {k: classes_missing(man, f["val"], classes)
                   for k, f in enumerate(split["folds"])}
    other = {k: m for k, m in missing_val.items() if m and k != a.fold}
    print(f"fold {a.fold} (this run): {len(split['folds'][a.fold]['val'])} val clips; classes "
          f"missing from val: {missing_val[a.fold] or 'none'}"
          + (f" | split check, other folds: {other}" if other else ""))
    subj_of = dict(zip(man.name, man.subject_id))
    fps_of = dict(zip(man.name, man.get("effective_fps", pd.Series(30.0, index=man.index))))
    fold = split["folds"][a.fold]
    if a.all_dev:
        fold = all_dev_fold(split)
        print(f"all-dev: training on {len(fold['train'])} dev clips, no validation fold")

    dcfg = DataConfig(a.skeletons_root, a.source, a.quality_gate, a.selection,
                      PreprocessConfig(include_hands=a.hands, smoothing=a.smoothing,
                                       max_gap=a.max_gap, target_fps=a.fps),
                      vis_threshold=a.vis_threshold)
    g = body_graph(include_head=True, include_hands=a.hands)
    names = fold["train"] + fold["val"] + (split["test"] if a.evaluate_test else [])
    clips = load_or_build(names, fps_of, dcfg, REPO, REPO / a.cache_root)
    extra_names, extra_dropped = [], []
    if a.extra_train and not a.evaluate_test:
        ex = pd.read_csv(REPO / a.extra_train, dtype={"subject_id": str})
        unknown = set(ex["class"]) - set(classes)
        if unknown:
            raise SystemExit(f"extra clips of classes outside the split: {unknown}")
        extra_names, extra_dropped = select_extra_train(ex, split, a.fold, subj_of)
        labels_of.update({n: classes.index(c) for n, c in zip(ex["name"], ex["class"])})
        subj_of.update(dict(zip(ex["name"], ex["subject_id"])))
        fps_of.update(dict(zip(ex["name"], ex["effective_fps"])))
        dcfg_x = DataConfig(a.extra_skeletons_root, a.source, a.quality_gate, a.selection,
                            dcfg.pre, vis_threshold=a.vis_threshold)
        clips.update(load_or_build(extra_names, fps_of, dcfg_x, REPO, REPO / a.cache_root))
        print(f"extra-train: +{len(extra_names)} clips; dropped {len(extra_dropped)} "
              f"(same person in fold {a.fold} val): {extra_dropped}")
    common = dict(clips=clips, labels=labels_of, layout=g.layout, win=a.win, stride=a.stride)
    val_ds = WindowDataset(names=fold["val"], max_windows=None, train=False, **common)

    cfg = yaml.safe_load(open(REPO / a.config, encoding="utf-8"))
    if a.drop_prob is not None:
        cfg["model_args"]["drop_prob"] = a.drop_prob
    if a.weight_decay is not None:
        cfg["optimizer_args"]["SGD"]["weight_decay"] = a.weight_decay
    recipe = None
    if a.model == "efficientgcn":
        net = models.create(cfg["model_type"], **cfg["model_args"],
                            data_shape=[3, 4, a.win, g.num_node, 1], num_class=len(classes),
                            A=torch.Tensor(g.A), parts=g.parts).to(device)
    else:                                   # Stage 7: the authors' recipe, nothing from the config
        recipe = research_models.RECIPES[a.model]
        if (a.epochs, a.batch) != (recipe["epochs"], recipe["batch"]) and not a.max_steps:
            raise SystemExit(f"--model {a.model}: pass the recipe's --epochs {recipe['epochs']} "
                             f"--batch {recipe['batch']}")
        if a.drop_prob is not None or a.weight_decay is not None:
            raise SystemExit("--drop-prob / --weight-decay apply to EfficientGCN only")
        net = research_models.create(a.model, len(classes), g).to(device)

    if a.evaluate_test:
        net.load_state_dict(torch.load(out / "best.pt", map_location=device))
        names_test = TestSetGuard(REPO / a.split).open(run_id=str(out), purpose=a.test_purpose)
        test_ds = WindowDataset(names=names_test, max_windows=None, train=False, **common)
        ids, cp, _, _, _ = predict(net, test_ds, device)
        m = write_eval(out, "test", test_ds.names, labels_of, subj_of, ids, cp, classes)
        print(f"TEST (once): top1 {m['top1']:.4f} macro-F1 {m['macro_f1']:.4f} "
              f"CI {m['macro_f1_ci95']}")
        return

    unknown = set(a.lower_drop_classes) - set(classes)
    if a.lower_drop_p and unknown:
        raise SystemExit(f"--lower-drop-classes not in the split: {unknown}")
    aug = AugConfig(a.joint_noise, a.joint_drop, a.rotate_deg, a.scale_aug,
                    lower_drop_p=a.lower_drop_p,
                    lower_drop_labels=tuple(classes.index(c) for c in a.lower_drop_classes)
                    if a.lower_drop_p else ())
    train_ds = WindowDataset(names=fold["train"] + extra_names, max_windows=a.max_windows,
                             train=True,
                             mirror_p=0.0 if a.no_mirror else 0.5, seed=a.seed, aug=aug,
                             **common)
    cap_info = None
    if a.cap_person_windows:
        cap_info = cap_person_windows(train_ds, subj_of, a.cap_person_windows)
        print(f"cap-person-windows {a.cap_person_windows}: {cap_info['before']} -> "
              f"{cap_info['after']} train windows; capped groups: {cap_info['capped']}")
    crit, sampler, imb = make_criterion_and_sampler(a.imbalance, train_ds.labels,
                                                    len(classes), a.seed)
    if a.label_smoothing:
        if not isinstance(crit, torch.nn.CrossEntropyLoss):
            raise SystemExit(f"--label-smoothing needs a cross-entropy loss, not {type(crit)}")
        crit.label_smoothing = a.label_smoothing
    crit = crit.to(device)
    gen = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(train_ds, batch_size=a.batch, shuffle=sampler is None, sampler=sampler,
                        num_workers=0, drop_last=True, generator=gen)
    if recipe is None:
        oa = cfg["optimizer_args"]["SGD"]
        opt = torch.optim.SGD(net.parameters(), lr=oa["lr"], momentum=oa["momentum"],
                              nesterov=oa["nesterov"], weight_decay=oa["weight_decay"])
        warm, total = cfg["scheduler_args"]["cosine"]["warm_up"], a.epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else
                                                  0.5 * (1 + math.cos(math.pi * (e - warm) /
                                                                      max(total - warm, 1))))
    else:
        opt = torch.optim.SGD(net.parameters(), lr=recipe["lr"], momentum=0.9, nesterov=True,
                              weight_decay=recipe["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: research_models.lr_factor(
            e, recipe["steps"], recipe["warmup"]))
    meta = {"args": vars(a), "data_config": asdict(dcfg), "cache_key": dcfg.key(),
            "model": a.model, "recipe": recipe,
            "params": sum(p.numel() for p in net.parameters()),
            "imbalance": imb, "augmentation": asdict(aug),
            "model_drop_prob": cfg["model_args"]["drop_prob"] if recipe is None else None,
            "sgd_weight_decay": (cfg["optimizer_args"]["SGD"]["weight_decay"] if recipe is None
                                 else recipe["weight_decay"]),
            "label_smoothing": a.label_smoothing, "git_hash": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                text=True).stdout.strip(),
            "device": str(device), "torch": torch.__version__,
            "train_clips": len(fold["train"]) + len(extra_names),
            "extra_train": a.extra_train, "extra_train_clips": extra_names,
            "extra_train_dropped_same_person_in_val": extra_dropped,
            "train_windows": len(train_ds), "cap_person_windows": cap_info,
            "val_clips": len(fold["val"]), "val_windows": len(val_ds),
            "clips_without_windows": train_ds.dropped_clips + val_ds.dropped_clips,
            "num_node": g.num_node, "classes": classes,
            "val_classes_missing_per_fold": missing_val,
            "val_classes_missing_this_fold": missing_val[a.fold],
            "clip_score": "mean of window logits",
            "val_macro_f1_over": "classes present in val"}
    (out / "run_config.json").write_text(json.dumps(meta, indent=2, default=str),
                                         encoding="utf-8")
    print(f"device {device}; train {len(fold['train'])}"
          + (f" + {len(extra_names)} extra" if extra_names else "")
          + f" clips / {len(train_ds)} windows; "
          f"val {len(fold['val'])} clips / {len(val_ds)} windows; V={g.num_node}")

    best, step, log = (-1.0, np.inf), 0, []
    for ep in range(a.epochs):
        net.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for x, y, _ in loader:
            x, y = x.to(device).float(), y.to(device)
            logits, _ = net(x)
            loss = crit(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        sched.step()
        if a.all_dev:                                  # no validation fold
            row = {"epoch": ep + 1, "lr": opt.param_groups[0]["lr"],
                   "train_loss": tl / max(tn, 1), "train_acc": tc / max(tn, 1),
                   "sec": round(time.time() - t0, 1)}
            log.append(row)
            print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()), flush=True)
            if a.max_steps and step >= a.max_steps:
                break
            continue
        ids, cp, vloss, wl, wy = predict(net, val_ds, device)
        vacc, vf1 = clip_scores(val_ds.names, labels_of, ids, cp)
        from sklearn.metrics import f1_score
        wacc = float((wl.argmax(1) == wy).mean())
        wf1 = float(f1_score(wy, wl.argmax(1), labels=sorted(set(wy.tolist())),
                             average="macro", zero_division=0))
        row = {"epoch": ep + 1, "lr": opt.param_groups[0]["lr"], "train_loss": tl / max(tn, 1),
               "train_acc": tc / max(tn, 1), "val_loss": vloss, "val_top1": vacc,
               "val_macro_f1": vf1, "val_win_top1": wacc, "val_win_macro_f1": wf1,
               "sec": round(time.time() - t0, 1)}
        log.append(row)
        if (vf1, -vloss) > (best[0], -best[1]):
            best = (vf1, vloss)
            torch.save(net.state_dict(), out / "best.pt")
            row["best"] = 1
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                       for k, v in row.items()), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    with open(out / "train_log.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]) + ["best"])
        w.writeheader()
        w.writerows(log)

    torch.save(net.state_dict(), out / "last.pt")
    if a.all_dev:
        print(f"ALL-DEV done: {log[-1]['epoch']} epochs, last.pt saved")
        return
    best_epoch = max(r["epoch"] for r in log if r.get("best"))
    summary = {"best_epoch": best_epoch, "last_epoch": log[-1]["epoch"],
               "val_classes_missing": missing_val[a.fold]}
    for tag, ckpt, ep_n in (("best", "best.pt", best_epoch), ("last", "last.pt", log[-1]["epoch"])):
        net.load_state_dict(torch.load(out / ckpt, map_location=device))
        ids, cp, _, wl, wy = predict(net, val_ds, device)
        m = write_eval(out, f"val_{tag}", val_ds.names, labels_of, subj_of, ids, cp, classes)
        mw = write_window_eval(out, f"val_{tag}_window", val_ds, subj_of, wl, wy, classes)
        summary[tag] = {"epoch": ep_n, "clip_top1": m["top1"], "clip_macro_f1": m["macro_f1"],
                        "clip_top1_ci95": m["top1_ci95"],
                        "clip_macro_f1_ci95": m["macro_f1_ci95"],
                        "window_top1": mw["top1"], "window_macro_f1": mw["macro_f1"],
                        "per_class_f1": {pc["class"]: round(pc["f1"], 4)
                                         for pc in m["per_class"] if pc["support"] > 0}}
        print(f"VAL {tag} (epoch {ep_n}): clip top1 {m['top1']:.4f} macro-F1 "
              f"{m['macro_f1']:.4f} CI {m['macro_f1_ci95']} | window top1 {mw['top1']:.4f} "
              f"macro-F1 {mw['macro_f1']:.4f}")
    (out / "summary_val.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
