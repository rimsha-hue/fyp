"""Stage 8: train the V-JEPA 2 attentive probe on cached frozen features, one fold x seed, last epoch scored.

Recipe = the authors' SSv2 ViT-L probe (configs/eval/vitl/ssv2.yaml + evals/video_classification_frozen/
eval.py), fixed before running:
- probe: AttentiveClassifier, 4 blocks (3 self-attention + 1 cross-attention with one learnable query),
  16 heads, embed 1024, activation checkpointing; input = the tokens of the 2 segments concatenated
  (2 x 2048 = 4096 tokens, no positional embedding: use_pos_embed false);
- AdamW, LR cosine to 0, no warm-up, constant weight decay, cross-entropy, fp16 autocast + GradScaler,
  scheduler stepped at the start of every iteration, 20 epochs, data reshuffled every epoch;
- ONE head (the authors train 20 heads and report the best one on the evaluation set; that is selection on
  the validation folds, so it is not done): lr 3e-4, weight decay 0.8 = the middle learning rate of the grid
  that the authors' SSv2 and Diving-48 recipes share ({1e-3, 3e-4, 1e-4} x {0.8});
- batch 16 per step (the authors' global batch is 256; our ~262 training clips per fold would give one step
  per epoch). The learning rate is not rescaled: AdamW's step size does not scale with the batch the way
  SGD's does.
Epoch e reads cached training draw e (see vjepa2_features.py). Evaluation: the 3 spatial views of the 2
fixed segments, plain and flipped; logits per view are saved and combined by scripts/eval_models.py.
Test set never read (clip lists come from the A2 folds; asserted).

  python scripts/train_vjepa2_probe.py --fold 0 --seed 0 --device cuda:0
  python scripts/train_vjepa2_probe.py --all-dev --seed 0 --device cuda:0     # final probe
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.split import classes_from_split  # noqa: E402
from src.research.vjepa2.probe import AttentiveClassifier, make_optimizer  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
from train_research import all_dev_fold  # noqa: E402

D = REPO / "results/stage_6_sgkf_split"
SPLIT = D / "split_dev_sgkf_v3_no_instagram.json"
FEATS = REPO / "workdir/research/s8_vjepa2_feats"
RECIPE = {"source": "V-JEPA 2 configs/eval/vitl/ssv2.yaml + evals/video_classification_frozen/eval.py",
          "num_probe_blocks": 4, "num_heads": 16, "epochs": 20, "lr": 3e-4, "final_lr": 0.0,
          "weight_decay": 0.8, "warmup": 0.0, "batch": 16, "segments": 2, "views": 3,
          "head_rule": "single head fixed in advance: middle lr of the SSv2 and Diving-48 shared grid "
                       "{1e-3, 3e-4, 1e-4} x wd {0.8}; no head chosen on validation"}


def key(n):
    return n.replace("/", "__")


class TrainSet(torch.utils.data.Dataset):
    """Item i of epoch e = cached draw (e mod draws) of clip i: (2 segments x 2048, 1024) tokens."""

    def __init__(self, names, labels, feats, epoch=0):
        self.names, self.labels, self.feats, self.epoch = names, labels, feats, epoch

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        a = np.load(self.feats / "train" / f"{key(self.names[i])}.npy", mmap_mode="r")
        x = np.asarray(a[self.epoch % a.shape[0]]).reshape(-1, a.shape[-1])
        return torch.from_numpy(x), self.labels[i]


@torch.no_grad()
def predict(probe, names, feats, device):
    """(N, 3 views, C) logits for the plain and the flipped evaluation inputs."""
    probe.eval()
    plain, mirror = [], []
    for n in names:
        a = np.load(feats / "eval" / f"{key(n)}.npy")                     # (2 flip, 2 seg, 3 view, 2048, 1024)
        x = torch.from_numpy(a).to(device).permute(0, 2, 1, 3, 4).reshape(2 * a.shape[2], -1, a.shape[-1])
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            L = probe(x).float().cpu().numpy().reshape(2, a.shape[2], -1)
        plain.append(L[0])
        mirror.append(L[1])
    return np.stack(plain), np.stack(mirror)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--all-dev", action="store_true",
                    help="final probe: train on all 328 A2 dev clips (cached features), no val, last.pt only "
                         "(default out: workdir/research/final_vjepa2_s*)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--feats", default=str(FEATS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test only")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if (a.fold is None) == (not a.all_dev):
        raise SystemExit("give exactly one of --fold N or --all-dev")
    feats = Path(a.feats)
    default = f"final_vjepa2_s{a.seed}" if a.all_dev else f"s8_vjepa2_s{a.seed}_f{a.fold}"
    out = Path(a.out) if a.out else REPO / "workdir/research" / default
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    man = pd.read_csv(D / "manifest_dev_v3.csv", dtype={"subject_id": str}).drop_duplicates("name")
    classes = classes_from_split(man, split)
    lab = {n: classes.index(c) for n, c in zip(man["name"], man["class"]) if c in classes}
    if a.all_dev:                                       # every dev clip, no val (asserts no test clip)
        tr, va = all_dev_fold(split)["train"], []
    else:
        tr, va = split["folds"][a.fold]["train"], split["folds"][a.fold]["val"]
    assert not (set(tr) | set(va)) & set(split["test"]), "test clip in a fold"
    if a.max_steps:                                     # smoke test: only clips that have cached features
        tr = [n for n in tr if (feats / "eval" / f"{key(n)}.npy").exists()]
        va = [n for n in va if (feats / "eval" / f"{key(n)}.npy").exists()] or tr[:2]

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    r = RECIPE
    probe = AttentiveClassifier(embed_dim=1024, num_heads=r["num_heads"], depth=r["num_probe_blocks"],
                                num_classes=len(classes), use_activation_checkpointing=True).to(device)
    ds = TrainSet(tr, [lab[n] for n in tr], feats)
    g = torch.Generator().manual_seed(a.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=r["batch"], shuffle=True, drop_last=False, generator=g,
                                         num_workers=a.workers, persistent_workers=False)
    ipe = len(loader)
    opt, sched, wd_sched = make_optimizer(probe, r["lr"], r["weight_decay"], ipe, r["epochs"], r["final_lr"],
                                          r["warmup"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = torch.nn.CrossEntropyLoss()
    n_params = sum(p.numel() for p in probe.parameters())
    (out / "run_config.json").write_text(json.dumps({
        "arm": "vjepa2", "fold": "all-dev" if a.all_dev else a.fold, "seed": a.seed, "split": str(SPLIT.relative_to(REPO)),
        "features": str(feats), "classes": classes, "recipe": r, "probe_params": n_params,
        "train_clips": len(tr), "val_clips": len(va), "iterations_per_epoch": ipe, "device": str(device),
        "selection": "last epoch", "max_steps": a.max_steps}, indent=2), encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log, step = [], 0
    for ep in range(r["epochs"]):
        ds.epoch = ep
        probe.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for x, y in loader:
            sched.step()
            wd_sched.step()
            x, y = x.to(device, non_blocking=True), y.to(device)
            if device.type != "cuda":                   # CPU smoke tests: no fp16 autocast on CPU
                x = x.float()
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = probe(x)
            loss = crit(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            step += 1
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
            if a.max_steps and step >= a.max_steps:
                break
        log.append({"epoch": ep + 1, "lr": opt.param_groups[0]["lr"], "train_loss": tl / max(tn, 1),
                    "train_acc": tc / max(tn, 1), "sec": round(time.time() - t0, 1)})
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in log[-1].items()),
              flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    peak_train = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    torch.save(probe.state_dict(), out / "last.pt")
    if a.all_dev:
        cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
        cfg["peak_gpu_mem_train_gb"] = round(peak_train, 2) if peak_train else None
        (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"ALL-DEV done vjepa2 s{a.seed}: {len(tr)} train clips, {step} steps, "
              f"train acc {log[-1]['train_acc']:.4f}, last.pt saved", flush=True)
        return
    plain, mirror = predict(probe, va, feats, device)
    np.savez(out / "val_logits_last.npz", clip=np.array(va), label=np.array([lab[n] for n in va]),
             plain=plain, mirror=mirror, classes=np.array(classes))
    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    cfg["peak_gpu_mem_train_gb"] = round(peak_train, 2) if peak_train else None
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    acc = float((plain.mean(1).argmax(1) == np.array([lab[n] for n in va])).mean())
    print(f"DONE vjepa2 s{a.seed} f{a.fold}: {len(tr)} train / {len(va)} val clips, {step} steps, "
          f"val top1 (a) {acc:.4f}, peak train mem {cfg['peak_gpu_mem_train_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
