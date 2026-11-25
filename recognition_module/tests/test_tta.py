"""Prediction-time options (scripts/eval_tta.py): mirror TTA must equal the training mirror,
and the seed ensemble must only average aligned windows (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_tta import mirror_batch, option_logits  # noqa: E402

from src.research.dataset_v2 import WindowDataset  # noqa: E402
from src.research.preprocess import PreprocessConfig, preprocess_clip  # noqa: E402


def clip(T=90, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.3, (1, 33, 3)) + 0.05 * np.sin(np.arange(T) / 5)[:, None, None]
    v = np.ones(T, bool)
    v[40:45] = False                                    # some missing frames -> masks not all 1
    return preprocess_clip(x.astype(np.float32), v, PreprocessConfig())


def ds(c, train, mirror_p=0.0):
    return WindowDataset(clips={"a/1": c}, names=["a/1"], labels={"a/1": 0}, layout=c["layout"],
                         win=60, stride=10, train=train, mirror_p=mirror_p, seed=1)


def test_mirror_batch_equals_training_mirror():
    c = clip()
    plain, mirrored = ds(c, train=False), ds(c, train=True, mirror_p=1.0)
    x = torch.stack([plain[i][0] for i in range(len(plain))])
    y = torch.stack([mirrored[i][0] for i in range(len(mirrored))])
    assert not torch.equal(x, y)
    assert torch.equal(mirror_batch(x, c["layout"]), y)


def test_mirror_batch_twice_is_identity_and_input_untouched():
    c = clip(seed=2)
    d = ds(c, train=False)
    x = torch.stack([d[i][0] for i in range(len(d))])
    x0 = x.clone()
    assert torch.equal(mirror_batch(mirror_batch(x, c["layout"]), c["layout"]), x)
    assert torch.equal(x, x0)


def fake_run(plain, mirror, starts=(0, 1, 2)):
    return {"clip": np.array(["a/1"] * len(starts)), "start": np.array(starts), "label": np.zeros(len(starts), int),
            "plain": np.asarray(plain, np.float32), "mirror": np.asarray(mirror, np.float32)}


def test_options_b_c_d_logits():
    p0, m0, p1, m1 = (np.full((3, 2), v) for v in (1.0, 3.0, 5.0, 7.0))
    runs = {(0, 0, 1): fake_run(p0, m0), (1, 0, 1): fake_run(p1, m1),
            (0, 0, 15): fake_run(p0[:1], m0[:1], (0,))}
    assert np.array_equal(option_logits("a", 0, 0, runs, 15, 1)[1], p0[:1])
    assert np.array_equal(option_logits("b", 1, 0, runs, 15, 1)[1], p1)
    assert np.allclose(option_logits("c", 0, 0, runs, 15, 1)[1], 2.0)
    assert np.allclose(option_logits("d", "ens", 0, runs, 15, 1)[1], 4.0)
    runs[(1, 0, 1)] = fake_run(p1, m1, (0, 1, 3))                      # misaligned windows
    with pytest.raises(AssertionError):
        option_logits("d", "ens", 0, runs, 15, 1)
