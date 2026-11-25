"""Ablation options: defaults unchanged, joint noise/dropout consistency,
rotation/scale, hand layout (synthetic data only)."""
import numpy as np
import pytest

from src.research.dataset_v2 import AugConfig, WindowDataset, joint_noise_drop, rotate_scale
from src.research.preprocess import PreprocessConfig, fill_gaps, preprocess_clip
from src.research.skeleton_layout import BodyLayout, body_graph


def make_clip(T=80, seed=0, hands=False, gap=None):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.3, (1, 33, 3))
    x = base + 0.05 * np.sin(np.arange(T) / 5)[:, None, None] * rng.normal(1, 0.2, (1, 33, 3))
    x = x.astype(np.float32)
    valid = np.ones(T, bool)
    if gap is not None:
        valid[gap[0]:gap[1]] = False
        x[~valid] = np.nan
    return preprocess_clip(x, valid, PreprocessConfig(include_hands=hands))


@pytest.fixture
def ds_args():
    c = make_clip()
    clips = {"a/1": c}
    return dict(clips=clips, names=["a/1"], labels={"a/1": 0}, layout=c["layout"], win=60,
                stride=15)


def test_default_aug_is_identity(ds_args):
    d0 = WindowDataset(train=True, mirror_p=0.0, seed=1, **ds_args)
    d1 = WindowDataset(train=True, mirror_p=0.0, seed=1, aug=AugConfig(), **ds_args)
    for i in range(len(d0)):
        assert np.array_equal(d0[i][0].numpy(), d1[i][0].numpy())
    # and equal to the cached arrays themselves
    c, s = ds_args["clips"]["a/1"], d0.items[0][1]
    x = d0[0][0].numpy()[..., 0]                    # (3, 4, T, V)
    assert np.array_equal(x[0, :3].transpose(1, 2, 0), c["joints"][s:s + 60])


def test_noise_drop_zero_reproduces_velocity_and_bones():
    c = make_clip(gap=(30, 45))                     # long gap -> masked frames
    br, ms = joint_noise_drop(c["joints"], c["joint_mask"], c["layout"],
                              np.random.default_rng(0))
    np.testing.assert_allclose(br[0], c["joints"])
    np.testing.assert_allclose(br[1][1:], c["velocity"][1:], atol=1e-6)
    np.testing.assert_allclose(br[2], c["bones"], atol=1e-6)
    assert np.array_equal(ms[1][1:], c["velocity_mask"][1:])
    assert np.array_equal(ms[2], c["bone_mask"])


def test_drop_all_and_noise_only_on_present_joints():
    c = make_clip(gap=(30, 45))
    rng = np.random.default_rng(0)
    br, ms = joint_noise_drop(c["joints"], c["joint_mask"], c["layout"], rng, drop=1.0)
    assert not any(m.any() for m in ms) and all(not b.any() for b in br)
    br, ms = joint_noise_drop(c["joints"], c["joint_mask"], c["layout"], rng, noise=0.05)
    missing = ~c["joint_mask"]
    assert np.all(br[0][missing] == 0)              # missing joints stay zero
    assert np.abs(br[0] - c["joints"])[c["joint_mask"]].mean() > 0.01
    # bones stay consistent with the augmented joints
    np.testing.assert_allclose(br[2], np.where(ms[2][..., None], c["layout"].bones(br[0]), 0),
                               atol=1e-6)


def test_rotate_scale_properties():
    c = make_clip()
    j, b = c["joints"], c["bones"]
    rng = np.random.default_rng(3)
    rj, rb = rotate_scale([j, b], rng, rotate_deg=30, scale=0.0)
    np.testing.assert_allclose(rj[..., 1], j[..., 1], atol=1e-6)          # vertical kept
    np.testing.assert_allclose(np.hypot(rj[..., 0], rj[..., 2]),
                               np.hypot(j[..., 0], j[..., 2]), atol=1e-5)  # xz norm kept
    np.testing.assert_allclose(rb, c["layout"].bones(rj), atol=1e-5)      # same transform
    sj, = rotate_scale([j], np.random.default_rng(0), rotate_deg=0, scale=0.1)
    ratio = np.linalg.norm(sj) / np.linalg.norm(j)
    assert 0.9 <= ratio <= 1.1
    z = np.zeros((5, 19, 3), np.float32)
    assert not rotate_scale([z], rng, 15, 0.1)[0].any()                  # zeros stay zero


def test_aug_only_on_training_windows(ds_args):
    aug = AugConfig(joint_noise=0.1, joint_drop=0.2, rotate_deg=15, scale=0.1)
    ev = WindowDataset(train=False, aug=aug, **ds_args)
    plain = WindowDataset(train=False, **ds_args)
    assert np.array_equal(ev[0][0].numpy(), plain[0][0].numpy())
    tr = WindowDataset(train=True, mirror_p=0.0, aug=aug, seed=0, **ds_args)
    assert not np.array_equal(tr[0][0].numpy(), plain[0][0].numpy())


def test_hand_layout_v25():
    c = make_clip(hands=True)
    assert c["joints"].shape[1] == 25
    lay = BodyLayout(include_head=True, include_hands=True)
    perm = lay.mirror_perm
    assert np.array_equal(perm[perm], np.arange(25))                      # involution
    g = body_graph(include_head=True, include_hands=True)
    assert g.num_node == 25 and g.A.shape[-1] == 25


def test_long_gap_interpolation_option():
    T = 40
    y = np.zeros((T, 2, 3), np.float32)
    y[:, :, 0] = np.arange(T)[:, None]
    valid = np.ones(T, bool)
    valid[10:30] = False                            # 20-frame gap
    y[~valid] = np.nan
    f5, s5 = fill_gaps(y, valid, max_gap=5)
    f30, s30 = fill_gaps(y, valid, max_gap=30)
    assert np.isnan(f5[15]).all()                   # default: long gap stays missing
    np.testing.assert_allclose(f30[10:30, 0, 0], np.arange(10, 30), atol=1e-5)
