"""Stage 7: model size and speed (no training, no data beyond clip lengths; test set not read).

For each arm: parameters; GFLOPs per model input counted with torch.utils.flop_counter (reported as
multiply-adds, i.e. FLOPs / 2, the convention of the EfficientGCN / CTR-GCN / ST-GCN papers); and
inference time per clip on the GPU for option (a) and option (d), for a clip of median length among
the 328 A2 clips. Timing = model forward passes only (batch = all windows of the clip; d = stride-1
windows x 2 (mirror) x 2 models), median of 50 runs after 10 warm-up runs, torch.cuda.synchronize.

  python scripts/bench_models.py --out results/stage_7_model_comparison --device cuda:0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import model as models  # noqa: E402
from src.dataset.graphs import Graph  # noqa: E402
from src.research import models as research_models  # noqa: E402
from src.research.skeleton_layout import body_graph  # noqa: E402
from src.research.windows import window_starts  # noqa: E402

WIN, NUM_CLASS = 60, 10


def build(arm):
    cfg = yaml.safe_load(open(REPO / "configs/3001.yaml", encoding="utf-8"))
    if arm == "original":
        g = Graph("gym-xsub")
        shape = [3, 6, 150, g.num_node, 1]
        net = models.create(cfg["model_type"], **cfg["model_args"], data_shape=shape, num_class=NUM_CLASS,
                            A=torch.Tensor(g.A), parts=g.parts)
        return net, shape
    g = body_graph(include_head=True, include_hands=False)
    shape = [3, 4, WIN, g.num_node, 1]
    if arm == "efficientgcn":
        net = models.create(cfg["model_type"], **cfg["model_args"], data_shape=shape, num_class=NUM_CLASS,
                            A=torch.Tensor(g.A), parts=g.parts)
    else:
        net = research_models.create(arm, NUM_CLASS, g)
    return net, shape


def gflops(net, shape):
    x = torch.randn(1, *shape)
    with FlopCounterMode(display=False) as fc:
        net(x)
    return fc.get_total_flops() / 2 / 1e9


@torch.no_grad()
def time_ms(net, x, models_n, device, reps=50):
    x = x.to(device)
    for _ in range(10):
        for _ in range(models_n):
            net(x)
    torch.cuda.synchronize()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(models_n):
            net(x)
        torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def median_clip_frames():
    split = json.loads((REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json")
                       .read_text(encoding="utf-8"))
    rc = json.loads((REPO / "workdir/research/s6_sgkf_a2_s0_f0/run_config.json").read_text(encoding="utf-8"))
    cache = REPO / "data/processed/cache_research" / rc["cache_key"]
    lens = [len(np.load(cache / (n.replace("/", "__") + ".npz"))["mask"])
            for f in split["folds"] for n in f["val"]]
    return int(np.median(lens))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    device = torch.device(a.device)
    torch.backends.cudnn.benchmark = True
    T = median_clip_frames()
    n_a, n_d = len(window_starts(T, WIN, 15)), len(window_starts(T, WIN, 1))
    rows = []
    for arm in ["efficientgcn", "ctrgcn", "stgcn", "original"]:
        net, shape = build(arm)
        net.eval()
        row = {"arm": arm, "params": sum(p.numel() for p in net.parameters()),
               "gflops_per_input": round(gflops(net, shape), 3), "input": shape}
        net = net.to(device)
        if arm == "original":                      # one whole-clip input; d = clip + mirror, 2 models
            row["ms_per_clip_a"] = round(time_ms(net, torch.randn(1, *shape), 1, device), 2)
            row["ms_per_clip_d"] = round(time_ms(net, torch.randn(2, *shape), 2, device), 2)
            row["inputs_a"], row["inputs_d"] = 1, 4
        else:
            row["ms_per_clip_a"] = round(time_ms(net, torch.randn(n_a, *shape), 1, device), 2)
            row["ms_per_clip_d"] = round(time_ms(net, torch.randn(2 * n_d, *shape), 2, device), 2)
            row["inputs_a"], row["inputs_d"] = n_a, 4 * n_d
        rows.append(row)
        print(row, flush=True)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps({"median_clip_frames_30fps": T, "gpu":
                                                torch.cuda.get_device_name(device), "rows": rows},
                                               indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
