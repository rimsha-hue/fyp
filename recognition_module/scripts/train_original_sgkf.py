"""Stage 7 arm "original": Ali's original EfficientGCN setup, re-run on our 10 classes and SGKF folds.

What is original (his code is imported and used, not re-written):
- coordinates: src/pipeline/make_relative_coords.process_video (mid-hip origin, / torso length,
  missing frames = zero rows), 33 MediaPipe joints;
- clip -> tensor: src/reader/gym_reader.Gym_Reader._load_clip (uniform subsample to 300 frames, or pad
  by repeating the last frame); his low-pose filter (pose_ratio < 0.3 dropped);
- features: src/dataset/feeder_gym.Feeder_Gym (300 -> 150 frames, J/V/B with 6 channels each);
- graph: src/dataset/graphs.Graph("gym-xsub") (33 joints, centre 23);
- model + optimiser + schedule: configs/3001.yaml (EfficientGCN-B0, SGD lr 0.05 Nesterov wd 1e-4,
  batch 8, 70 epochs, cosine with 10 warm-up epochs stepped per iteration as in src/scheduler),
  CrossEntropy, shuffle + drop_last, cudnn.benchmark on (as src/initializer.py).

What is changed for a fair comparison (fixed before running):
- clips and folds = A2 (split_dev_sgkf_v3_no_instagram.json), skeletons = the same v2 skeletons as the
  other arms (skeletons_v2_dev_v3), 10 classes, seeds 0 and 1;
- the low-pose filter drops TRAINING clips only; every val clip is predicted (no silent drops);
- the LAST epoch is scored (no checkpoint chosen on the val/eval set);
- one sample per clip (his setup has no windows); for option (d) the clip is also predicted mirrored
  (x negated, left/right joints swapped, before his feature builder).
Test set never read (asserted).

  python scripts/train_original_sgkf.py prepare
  python scripts/train_original_sgkf.py train --fold 0 --seed 0 --device cuda:0
  python scripts/train_original_sgkf.py train --all-dev --seed 0 --device cuda:0   # final model
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import model as models  # noqa: E402
from src.dataset.feeder_gym import Feeder_Gym  # noqa: E402
from src.dataset.graphs import Graph  # noqa: E402
from src.pipeline.make_relative_coords import LANDMARK_NAMES, process_video  # noqa: E402
from src.reader.gym_reader import Gym_Reader  # noqa: E402
from src.research.split import classes_from_split  # noqa: E402
from src.scheduler.lr_schedulers import Cosine_Scheduler  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
from train_research import all_dev_fold  # noqa: E402

D = REPO / "results/stage_6_sgkf_split"
SPLIT = D / "split_dev_sgkf_v3_no_instagram.json"
SKEL = REPO / "data/processed/skeletons_v2_dev_v3"
REL = REPO / "data/processed/skeletons_rel_a2"          # new folder (gitignored); nothing overwritten
REL_V2 = REPO / "data/processed/skeletons_rel_v2"       # existing v2 relative coords (291 dev clips)
MAX_FRAME, MIN_POSE_RATIO = 300, 0.3


def mirror_perm_33() -> np.ndarray:
    """MediaPipe 33-joint left/right swap (nose stays)."""
    idx = {n: i for i, n in enumerate(LANDMARK_NAMES)}

    def other(n):
        return n.replace("left", "#").replace("right", "left").replace("#", "right")
    return np.array([idx[other(n)] for n in LANDMARK_NAMES])


def mirror_clip(data: np.ndarray) -> np.ndarray:
    """(C, T, V, M) relative coords -> left/right mirror (x negated about the mid-hip origin)."""
    out = data[:, :, mirror_perm_33()].copy()
    out[0] = -out[0]
    return out


def dev_clips():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev = sorted({n for f in split["folds"] for n in f["val"]})
    assert len(dev) == 328 and not set(dev) & set(split["test"])
    return split, dev


def prepare():
    """relative.npy for the 328 A2 dev clips with his script, into a new folder; check that the
    291 clips also in skeletons_rel_v2 come out identical."""
    _, dev = dev_clips()
    same = diff = 0
    for n in dev:
        process_video(SKEL / n, REL / n, align_shoulders=False, skip_existing=True)
        old = REL_V2 / n / "relative.npy"
        if old.exists():
            if np.array_equal(np.load(old), np.load(REL / n / "relative.npy")):
                same += 1
            else:
                diff += 1
    print(f"prepared {len(dev)} clips in {REL}; vs skeletons_rel_v2: {same} identical, {diff} different")


def fold_lists(split, fold, all_dev=False):
    """(train, val) clip lists: one SGKF fold, or (--all-dev, final model) every dev clip and no val."""
    if all_dev:
        return all_dev_fold(split)["train"], []
    return split["folds"][fold]["train"], split["folds"][fold]["val"]


def write_fold(split, fold, classes, man, out, all_dev=False):
    """Per-fold .npy/.pkl in his format (in the run folder only)."""
    loader = SimpleNamespace(max_frame=MAX_FRAME)
    label = {n: classes.index(c) for n, c in zip(man.name, man["class"]) if c in classes}
    info = {}
    tr, va = fold_lists(split, fold, all_dev)
    for phase, names in (("train", tr), ("eval", va)):
        if not names:                                      # --all-dev: no eval set
            continue
        data, paths, labels, lens, dropped = [], [], [], [], []
        for n in names:
            x, seq_len, pose_ratio = Gym_Reader._load_clip(loader, str(REL / n / "relative.npy"))
            if phase == "train" and pose_ratio < MIN_POSE_RATIO:
                dropped.append(n)
                continue
            data.append(x)
            paths.append(n)
            labels.append(label[n])
            lens.append(seq_len)
        arr = np.stack(data)
        np.save(out / f"{phase}_data.npy", arr)
        with open(out / f"{phase}_label.pkl", "wb") as f:
            pickle.dump((paths, labels, lens), f)
        if phase == "eval":
            np.save(out / "eval_mirror_data.npy", np.stack([mirror_clip(x) for x in arr]))
        info[phase] = {"clips": len(paths), "dropped_low_pose": dropped}
    return info


@torch.no_grad()
def predict(net, feeder, device):
    net.eval()
    out = []
    for x, _, _ in DataLoader(feeder, batch_size=8, shuffle=False):
        out.append(net(x.float().to(device))[0].cpu().numpy())
    return np.concatenate(out)


def train(fold, seed, device_name, max_steps=0, out=None, all_dev=False):
    split, _ = dev_clips()
    man = pd.read_csv(D / "manifest_dev_v3.csv", dtype={"subject_id": str}).drop_duplicates("name")
    classes = classes_from_split(man, split)
    cfg = yaml.safe_load(open(REPO / "configs/3001.yaml", encoding="utf-8"))
    default = f"final_orig_s{seed}" if all_dev else f"s7_orig_s{seed}_f{fold}"
    out = Path(out) if out else REPO / "workdir/research" / default
    (out / "data").mkdir(parents=True, exist_ok=True)
    info = write_fold(split, fold, classes, man, out / "data", all_dev)

    np.random.seed(seed)                                   # src/initializer.py init_environment
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    graph = Graph("gym-xsub")
    ga = cfg["dataset_args"]["gym"]
    feed = {p: Feeder_Gym(str(out / "data" / f"{p}_data.npy"), str(out / "data" / f"{lp}_label.pkl"),
                          inputs=ga["inputs"], num_frame=ga["num_frame"], connect_joint=graph.connect_joint)
            for p, lp in (("train", "train"), ("eval", "eval"), ("eval_mirror", "eval"))
            if not (all_dev and p != "train")}
    data_shape = [len(ga["inputs"]), 6, ga["num_frame"], graph.num_node, 1]
    net = models.create(cfg["model_type"], **cfg["model_args"], data_shape=data_shape,
                        num_class=len(classes), A=torch.Tensor(graph.A), parts=graph.parts).to(device)
    loader = DataLoader(feed["train"], batch_size=ga["train_batch_size"], shuffle=True,
                        drop_last=True, num_workers=0)
    opt = torch.optim.SGD(net.parameters(), **cfg["optimizer_args"]["SGD"])
    sch = Cosine_Scheduler(len(loader), **cfg["scheduler_args"]["cosine"])
    _, lr_lambda = sch.get_lambda()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    crit = torch.nn.CrossEntropyLoss().to(device)
    epochs = cfg["scheduler_args"]["cosine"]["max_epoch"]
    (out / "run_config.json").write_text(json.dumps({
        "arm": "original", "fold": "all-dev" if all_dev else fold, "seed": seed, "split": str(SPLIT.relative_to(REPO)),
        "relative_root": str(REL.relative_to(REPO)), "classes": classes, "data_shape": data_shape,
        "config": cfg, "epochs": epochs, "fold_info": info,
        "params": sum(p.numel() for p in net.parameters()), "device": str(device),
        "selection": "last epoch"}, indent=2), encoding="utf-8")
    log, step = [], 0
    for ep in range(epochs):
        net.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for x, y, _ in loader:                             # src/processor.py train()
            opt.zero_grad()
            x, y = x.float().to(device), y.long().to(device)
            logits, _ = net(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
            if max_steps and step >= max_steps:
                break
        log.append({"epoch": ep + 1, "lr": opt.param_groups[0]["lr"], "train_loss": tl / max(tn, 1),
                    "train_acc": tc / max(tn, 1), "sec": round(time.time() - t0, 1)})
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in log[-1].items()),
              flush=True)
        if max_steps and step >= max_steps:
            break
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    torch.save(net.state_dict(), out / "last.pt")
    if all_dev:
        print(f"ALL-DEV done original s{seed}: {info['train']['clips']} train clips "
              f"(dropped {len(info['train']['dropped_low_pose'])}), {log[-1]['epoch']} epochs, last.pt saved")
        return
    names = feed["eval"].sample_names
    np.savez(out / "val_logits_last.npz", clip=np.array(names), label=np.array(feed["eval"].labels),
             plain=predict(net, feed["eval"], device), mirror=predict(net, feed["eval_mirror"], device),
             classes=np.array(classes))
    print(f"DONE original s{seed} f{fold}: {info['train']['clips']} train clips "
          f"(dropped {len(info['train']['dropped_low_pose'])}), {len(names)} val clips")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "train"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out", default=None, help="smoke tests only (default: workdir/research/s7_orig_s*_f*)")
    ap.add_argument("--all-dev", action="store_true",
                    help="final model: train on all 328 A2 dev clips, no eval set, last.pt only "
                         "(default out: workdir/research/final_orig_s*)")
    a = ap.parse_args()
    prepare() if a.cmd == "prepare" else train(a.fold, a.seed, a.device, a.max_steps, a.out, a.all_dev)
