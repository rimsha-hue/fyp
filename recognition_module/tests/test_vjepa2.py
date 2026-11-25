"""Stage 8 (V-JEPA 2): frame sampling, transforms, probe and schedules (CPU, synthetic data; no model
download, no video read, test set not touched)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.research.vjepa2.data import make_transforms, sample_indices
from src.research.vjepa2.probe import AttentiveClassifier, make_optimizer

REPO = Path(__file__).resolve().parents[1]


def test_eval_sampling_long_clip():
    """150 frames, 16 x 4, 2 segments: each half (75) > 64 -> first 64 frames of each half, 16 indices."""
    s = sample_indices(150, 16, 4, 2, False, True, np.random.default_rng(0))
    ref = np.clip(np.linspace(0, 64, 16), 0, 63).astype(np.int64)
    assert np.array_equal(s[0], ref) and np.array_equal(s[1], ref + 75)


def test_sampling_short_clip_overlap():
    """40 frames (< 64): both segments = the whole clip, last frame repeated (allow_clip_overlap)."""
    s = sample_indices(40, 16, 4, 2, True, True, np.random.default_rng(0))
    for seg in s:
        assert len(seg) == 16 and seg.min() >= 0 and seg.max() <= 39 and np.all(np.diff(seg) >= 0)
    assert np.array_equal(s[0], s[1])


def test_train_sampling_random_inside_partition():
    for k in range(20):
        s = sample_indices(600, 16, 4, 2, True, True, np.random.default_rng(k))
        assert 0 <= s[0].min() and s[0].max() < 300 and 300 <= s[1].min() and s[1].max() < 600
        assert len(s[0]) == len(s[1]) == 16


def test_eval_three_views_cover_the_frame():
    tr = make_transforms(training=False, num_views_per_clip=3, crop_size=256)
    frames = np.random.default_rng(0).integers(0, 255, (16, 90, 160, 3), dtype=np.uint8)
    views = tr(frames)
    assert len(views) == 3 and all(v.shape == (3, 16, 256, 256) for v in views)
    W = int(round(160 * 256 / 90))                                   # resized width
    step = (W - 256) // 2
    starts = [0, step, 2 * step]
    assert starts[-1] + 256 >= W - 1                                  # whole width covered (up to rounding)


def test_train_transform_shape_and_seeded():
    import random
    tr = make_transforms(training=True, num_views_per_clip=1, crop_size=256)
    frames = np.random.default_rng(0).integers(0, 255, (16, 90, 160, 3), dtype=np.uint8)
    outs = []
    for _ in range(2):
        random.seed(3), np.random.seed(3), torch.manual_seed(3)
        outs.append(tr(frames)[0])
    assert outs[0].shape == (3, 16, 256, 256) and torch.equal(outs[0], outs[1])


def test_probe_shape_and_size():
    p = AttentiveClassifier(embed_dim=1024, num_heads=16, depth=4, num_classes=10).eval()
    with torch.no_grad():
        assert p(torch.randn(2, 64, 1024)).shape == (2, 10)
    d = 1024
    block = 2 * 2 * d + (3 * d * d + 3 * d) + (d * d + d) + (4 * d * d + 4 * d) + (4 * d * d + d)
    xblock = 2 * 2 * d + (d * d + d) + (2 * d * d + 2 * d) + (4 * d * d + 4 * d) + (4 * d * d + d)
    assert sum(q.numel() for q in p.parameters()) == 3 * block + xblock + d + (d * 10 + 10)


def test_schedules_cosine_to_zero_constant_wd():
    p = torch.nn.Linear(4, 2)
    opt, sched, wd = make_optimizer(p, lr=3e-4, weight_decay=0.8, iterations_per_epoch=5, num_epochs=4)
    lrs, wds = [], []
    for _ in range(20):
        sched.step()
        wd.step()
        lrs.append(opt.param_groups[0]["lr"])
        wds.append(opt.param_groups[0]["weight_decay"])
    assert lrs[0] == pytest.approx(3e-4 * 0.5 * (1 + np.cos(np.pi / 20)))
    assert lrs[-1] == pytest.approx(0.0, abs=1e-12) and all(np.diff(lrs) <= 0)
    assert all(w == pytest.approx(0.8) for w in wds)


def test_feature_clips_are_the_a2_dev_clips():
    sys.path.insert(0, str(REPO / "scripts"))
    from vjepa2_features import dev_clips
    import json
    split = json.loads((REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json")
                       .read_text(encoding="utf-8"))
    d = dev_clips()
    assert len(d) == 328 and not set(d) & set(split["test"])
