"""Other skeleton models for the Stage 7 comparison (ports with credit in each file).

All models see the same windows as EfficientGCN: our input is (N, 3 branches J/V/B, 4 = xyz + mask,
T, V, 1). CTR-GCN and ST-GCN take one stream, so `SingleStream` feeds them the 9 coordinate channels
(J xyz, V xyz, B xyz; masked joints are already 0) as one (N, 9, T, V, 1) tensor. The mask channel is not
given to them (CTR-GCN / ST-GCN have no mask input). Both return logits only; the wrapper returns
(logits, None) like EfficientGCN's (logits, feature).

RECIPES: the authors' published training settings, copied from their configs (no tuning on our folds).
"""
from __future__ import annotations

import numpy as np
import torch.nn as nn

from src.research.models import ctrgcn, stgcn

# The authors' training recipes (per-epoch learning rate; SGD momentum 0.9, Nesterov).
RECIPES = {
    # CTR-GCN, config/ucla/default.yaml: their small-data setting (NW-UCLA: 10 classes, 1 person,
    # ~1,000 training clips), batch 16 as published, so no scaling is needed.
    "ctrgcn": {"source": "CTR-GCN config/ucla/default.yaml", "lr": 0.1, "weight_decay": 1e-4,
               "batch": 16, "epochs": 65, "steps": [50], "warmup": 5, "model_args": {"drop_out": 0}},
    # ST-GCN, config/st_gcn/ntu-xsub/train.yaml: lr 0.1 at batch 64, steps [10, 50], 80 epochs, dropout 0.5.
    # Scaled to our batch 16 by the linear rule: lr 0.1 * 16 / 64 = 0.025 (epochs and steps unchanged).
    "stgcn": {"source": "ST-GCN config/st_gcn/ntu-xsub/train.yaml (lr scaled 64 -> 16)", "lr": 0.025,
              "weight_decay": 1e-4, "batch": 16, "epochs": 80, "steps": [10, 50], "warmup": 0,
              "model_args": {"dropout": 0.5, "edge_importance_weighting": True}},
}


def lr_factor(epoch: int, steps, warmup: int) -> float:
    """Multiplier of the base lr in epoch `epoch` (0-based), as in CTR-GCN main.py adjust_learning_rate
    and ST-GCN processor/recognition.py: linear warm-up, then x0.1 at every step epoch reached."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.1 ** int(np.sum(epoch >= np.array(steps)))


def ctrgcn_spatial_A(layout) -> np.ndarray:
    """CTR-GCN's 'spatial' labelling (graph/tools.get_spatial_graph) on our body layout:
    [identity, normalised inward (child -> parent), normalised outward]."""
    V = len(layout.names)

    def edge2mat(link):
        A = np.zeros((V, V))
        for i, j in link:
            A[j, i] = 1
        return A

    def normalize_digraph(A):
        Dl = A.sum(0)
        Dn = np.diag([1.0 / d if d > 0 else 0.0 for d in Dl])
        return A @ Dn

    inward = layout.edges                                # (child, parent), root excluded
    outward = [(j, i) for i, j in inward]
    I = edge2mat([(i, i) for i in range(V)])
    return np.stack([I, normalize_digraph(edge2mat(inward)),
                     normalize_digraph(edge2mat(outward))]).astype(np.float32)


class SingleStream(nn.Module):
    """(N, 3, 4, T, V, 1) -> one 9-channel stream (J, V, B xyz) -> net -> (logits, None)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    @staticmethod
    def pack(x):
        n, i, c, t, v, m = x.shape
        return x[:, :, :3].reshape(n, i * 3, t, v, m)

    def forward(self, x):
        return self.net(self.pack(x)), None


def create(name: str, num_class: int, graph, in_channels: int = 9) -> nn.Module:
    """graph = src.research.skeleton_layout.body_graph(...) (our MediaPipe body layout)."""
    V = graph.num_node
    if name == "ctrgcn":
        net = ctrgcn.Model(num_class=num_class, num_point=V, num_person=1,
                           A=ctrgcn_spatial_A(graph.layout), in_channels=in_channels,
                           **RECIPES["ctrgcn"]["model_args"])
    elif name == "stgcn":
        net = stgcn.Model(in_channels=in_channels, num_class=num_class, A=graph.A,
                          **RECIPES["stgcn"]["model_args"])
    else:
        raise ValueError(name)
    return SingleStream(net)
