"""Smoke test (no training): real clips -> Stage 3 preprocessing -> body-only
graph -> EfficientGCN-B0 forward + one backward pass on CPU.

The 3-branch feature packing here is only for the smoke test; the real
feature design is a Stage 3 ablation decision.

  python scripts/smoke_stage3.py --skeletons data/processed/skeletons
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import model as models  # noqa: E402
from src.research.preprocess import PreprocessConfig, load_clip, preprocess_clip  # noqa: E402
from src.research.skeleton_layout import body_graph  # noqa: E402

CLIPS = ["bench_press/bench press_16", "squat/squat_13", "decline_bench_press/dbp_5"]


def pack(out, T=64):
    j, v, b = out["joints"], out["velocity"], out["bones"]
    mask = out["mask"].astype(np.float32)[:, None, None] * np.ones_like(j)
    branches = [np.concatenate([j, mask], -1), np.concatenate([v, mask], -1),
                np.concatenate([b, mask], -1)]                # (T, V, 6) each
    x = np.stack(branches)                                   # (3, T, V, 6)
    x = x[:, :T] if x.shape[1] >= T else np.pad(x, ((0, 0), (0, T - x.shape[1]), (0, 0), (0, 0)))
    return x.transpose(0, 3, 1, 2)[..., None]                # (3, 6, T, V, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeletons", default="data/processed/skeletons")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / "configs/3001.yaml", encoding="utf-8"))
    for hands in (False, True):
        g = body_graph(include_head=True, include_hands=hands)
        batch = []
        for name in CLIPS:
            t0 = time.time()
            x, vis, valid = load_clip(REPO / a.skeletons / name, source="world")
            out = preprocess_clip(x, valid, PreprocessConfig(include_hands=hands))
            st = np.bincount(out["status"], minlength=3)
            print(f"hands={hands} {name}: T={len(valid)} observed/interp/missing={st.tolist()} "
                  f"torso={out['torso_scale']:.3f} ({time.time() - t0:.2f}s)")
            batch.append(pack(out))
        xb = torch.tensor(np.stack(batch))                   # (N, 3, 6, T, V, 1)
        net = models.create(cfg["model_type"], **cfg["model_args"],
                            data_shape=list(xb.shape[1:]), num_class=22,
                            A=torch.Tensor(g.A), parts=g.parts)
        logits, _ = net(xb)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 18, 4]))
        loss.backward()
        grads = sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
        n_par = sum(p.numel() for p in net.parameters())
        assert logits.shape == (3, 22) and torch.isfinite(logits).all() and grads > 0
        print(f"  graph V={g.num_node}, input {tuple(xb.shape)}, logits {tuple(logits.shape)}, "
              f"loss {loss.item():.3f}, params {n_par / 1e6:.3f}M, grad OK")


if __name__ == "__main__":
    main()
