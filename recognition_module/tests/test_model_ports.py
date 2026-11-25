"""Stage 7 ports: graphs match the authors' constructions, recipes match their configs, shapes, and the
original-setup mirror (synthetic data only; the external repos are only read if present)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.research import models as rm
from src.research.skeleton_layout import body_graph

REPO = Path(__file__).resolve().parents[1]
EXT = Path(os.environ.get("EXTERNAL_ROOT", REPO.parent / "external"))   # clones of the authors' repos (optional)
G = body_graph(include_head=True, include_hands=False)


def stgcn_spatial_reference(num_node, edges, center):
    """net/utils/graph.py (ST-GCN) 'spatial' strategy, max_hop 1, written out from the original."""
    A = np.zeros((num_node, num_node))
    for i, j in [(i, i) for i in range(num_node)] + edges + [(j, i) for i, j in edges]:
        A[i, j] = 1
    hop = np.full((num_node, num_node), np.inf)
    for d in (1, 0):
        hop[np.linalg.matrix_power(A, d) > 0] = d
    adj = (hop <= 1).astype(float)
    Dl = adj.sum(0)
    norm = adj @ np.diag([1 / x if x > 0 else 0 for x in Dl])
    out = []
    for h in (0, 1):
        root, close, far = (np.zeros((num_node, num_node)) for _ in range(3))
        for i in range(num_node):
            for j in range(num_node):
                if hop[j, i] == h:
                    if hop[j, center] == hop[i, center]:
                        root[j, i] = norm[j, i]
                    elif hop[j, center] > hop[i, center]:
                        close[j, i] = norm[j, i]
                    else:
                        far[j, i] = norm[j, i]
        out += [root] if h == 0 else [root + close, far]
    return np.stack(out)


def test_stgcn_uses_its_own_spatial_graph():
    ref = stgcn_spatial_reference(G.num_node, G.layout.edges, G.layout.center)
    assert np.allclose(ref, G.A)


def test_ctrgcn_spatial_graph():
    A = rm.ctrgcn_spatial_A(G.layout)
    assert A.shape == (3, 19, 19) and np.array_equal(A[0], np.eye(19))
    for k in (1, 2):                                   # column-normalised (normalize_digraph)
        s = A[k].sum(0)
        assert np.allclose(s[s > 0], 1)
    for c, p in G.layout.edges:                         # inward: child -> parent, outward reversed
        assert A[1][p, c] > 0 and A[2][c, p] > 0


@pytest.mark.parametrize("name", ["ctrgcn", "stgcn"])
def test_forward_shape_and_single_stream(name):
    net = rm.create(name, 10, G).eval()
    x = torch.randn(2, 3, 4, 60, 19, 1)
    logits, feat = net(x)
    assert logits.shape == (2, 10) and feat is None
    p = rm.SingleStream.pack(x)
    assert p.shape == (2, 9, 60, 19, 1)
    assert torch.equal(p[:, 3:6], x[:, 1, :3]) and torch.equal(p[:, 6:9], x[:, 2, :3])


def test_lr_schedules():
    c, s = rm.RECIPES["ctrgcn"], rm.RECIPES["stgcn"]
    assert [rm.lr_factor(e, c["steps"], c["warmup"]) for e in (0, 4, 5, 49)] == [0.2, 1.0, 1.0, 1.0]
    assert rm.lr_factor(50, c["steps"], c["warmup"]) == pytest.approx(0.1)
    assert [rm.lr_factor(e, s["steps"], s["warmup"]) for e in (0, 9)] == [1.0, 1.0]
    assert rm.lr_factor(10, s["steps"], 0) == pytest.approx(0.1)
    assert rm.lr_factor(79, s["steps"], 0) == pytest.approx(0.01)


@pytest.mark.skipif(not EXT.exists(), reason="external repos not present")
def test_recipes_match_author_configs():
    u = yaml.safe_load(open(EXT / "CTR-GCN/config/ucla/default.yaml", encoding="utf-8"))
    c = rm.RECIPES["ctrgcn"]
    assert (u["base_lr"], u["weight_decay"], u["batch_size"], u["num_epoch"], u["step"], u["warm_up_epoch"],
            u["nesterov"]) == (c["lr"], c["weight_decay"], c["batch"], c["epochs"], c["steps"], c["warmup"], True)
    n = yaml.safe_load(open(EXT / "st-gcn/config/st_gcn/ntu-xsub/train.yaml", encoding="utf-8"))
    s = rm.RECIPES["stgcn"]
    assert (n["weight_decay"], n["num_epoch"], n["step"]) == (s["weight_decay"], s["epochs"], s["steps"])
    assert s["lr"] == pytest.approx(n["base_lr"] * s["batch"] / n["batch_size"])
    assert n["model_args"]["dropout"] == s["model_args"]["dropout"]


def test_original_mirror():
    sys.path.insert(0, str(REPO / "scripts"))
    from src.pipeline.make_relative_coords import LANDMARK_NAMES
    from train_original_sgkf import mirror_clip, mirror_perm_33
    p = mirror_perm_33()
    assert np.array_equal(p[p], np.arange(33)) and p[0] == 0
    assert LANDMARK_NAMES[p[LANDMARK_NAMES.index("left_wrist")]] == "right_wrist"
    assert LANDMARK_NAMES[p[LANDMARK_NAMES.index("mouth_left")]] == "mouth_right"
    x = np.random.default_rng(0).normal(size=(3, 20, 33, 1)).astype(np.float32)
    m = mirror_clip(x)
    assert np.array_equal(mirror_clip(m), x)
    assert np.array_equal(m[0, :, 0], -x[0, :, 0]) and np.array_equal(m[1:, :, 11], x[1:, :, 12])
