"""Stage 3 layout and preprocessing tests."""
import numpy as np
import pytest

from src.research.preprocess import (INTERPOLATED, MISSING, OBSERVED, PreprocessConfig,
                                     fill_gaps, mirror, normalise, one_euro, preprocess_clip,
                                     savgol, velocity)
from src.research.skeleton_layout import MP, BodyLayout, body_graph

LAYOUTS = [BodyLayout(h, k) for h in (True, False) for k in (False, True)]


def tpose():
    """Synthetic standing pose in MediaPipe order (x right, y up, z depth)."""
    p = np.zeros((33, 3), np.float32)
    pts = {
        "nose": (0, 1.7, 0.1), "left_shoulder": (0.2, 1.45, 0), "right_shoulder": (-0.2, 1.45, 0),
        "left_elbow": (0.45, 1.45, 0), "right_elbow": (-0.45, 1.45, 0),
        "left_wrist": (0.7, 1.45, 0), "right_wrist": (-0.7, 1.45, 0),
        "left_pinky": (0.78, 1.42, 0), "right_pinky": (-0.78, 1.42, 0),
        "left_index": (0.8, 1.46, 0), "right_index": (-0.8, 1.46, 0),
        "left_thumb": (0.74, 1.5, 0), "right_thumb": (-0.74, 1.5, 0),
        "left_hip": (0.12, 0.95, 0), "right_hip": (-0.12, 0.95, 0),
        "left_knee": (0.13, 0.5, 0), "right_knee": (-0.13, 0.5, 0),
        "left_ankle": (0.13, 0.08, 0), "right_ankle": (-0.13, 0.08, 0),
        "left_heel": (0.13, 0.02, -0.05), "right_heel": (-0.13, 0.02, -0.05),
        "left_foot_index": (0.15, 0.0, 0.12), "right_foot_index": (-0.15, 0.0, 0.12),
    }
    for n, xyz in pts.items():
        p[MP[n]] = xyz
    return p


@pytest.mark.parametrize("L", LAYOUTS)
def test_index_mapping(L):
    y = L.from_mediapipe(tpose()[None])[0]
    assert y.shape == (L.num_joints, 3)
    for n in L.names:
        if n == "mid_hip":
            exp = (tpose()[23] + tpose()[24]) / 2
        elif n == "mid_shoulder":
            exp = (tpose()[11] + tpose()[12]) / 2
        else:
            exp = tpose()[MP[n]]
        np.testing.assert_allclose(y[L.index(n)], exp)
    assert len(set(L.names)) == L.num_joints
    assert all(not n.startswith(("left_eye", "mouth", "right_ear")) for n in L.names)
    assert ("left_index" in L.names) == L.include_hands


@pytest.mark.parametrize("L", LAYOUTS)
def test_adjacency_symmetric_and_connected(L):
    A = L.adjacency()
    assert np.array_equal(A, A.T) and np.all(np.diag(A) == 0)
    assert A.sum() == 2 * (L.num_joints - 1)          # a tree
    seen, todo = {L.center}, [L.center]
    while todo:
        i = todo.pop()
        for j in np.where(A[i])[0]:
            if j not in seen:
                seen.add(j)
                todo.append(j)
    assert len(seen) == L.num_joints


@pytest.mark.parametrize("L", LAYOUTS)
def test_no_zero_length_bones(L):
    b = np.linalg.norm(L.bones(L.from_mediapipe(tpose())), axis=-1)
    non_root = [i for i in range(L.num_joints) if L.parent[i] != i]
    assert L.parent[L.center] == L.center and len(non_root) == L.num_joints - 1
    assert np.all(b[non_root] > 1e-3)


@pytest.mark.parametrize("L", LAYOUTS)
def test_mirror_swap(L):
    y = L.from_mediapipe(tpose())[None] - L.from_mediapipe(tpose())[None][:, L.center:L.center + 1]
    m = mirror(y, L)
    for a, b in L.lr_pairs:
        np.testing.assert_allclose(m[0, a, 0], -y[0, b, 0])
        np.testing.assert_allclose(m[0, a, 1:], y[0, b, 1:])
    np.testing.assert_allclose(mirror(m, L), y)        # involution
    # symmetric T-pose is mirror-invariant
    np.testing.assert_allclose(m, y, atol=1e-6)


def test_graph_compatible_with_efficientgcn_partitions():
    for h, k in [(True, False), (True, True)]:
        g = body_graph(h, k)
        assert g.A.shape == (3, g.num_node, g.num_node)
        assert len(g.connect_joint) == g.num_node and g.center == 0
        assert sorted({j for p in g.parts for j in p}) == list(range(g.num_node))


def test_gap_handling_no_zero_fill():
    T = 20
    y = np.cumsum(np.ones((T, 2, 3)), axis=0).astype(np.float32)
    valid = np.ones(T, bool)
    valid[[0, 5, 6, 10, 11, 12, 13, 14, 15, 16, 19]] = False
    y[~valid] = np.nan
    f, st = fill_gaps(y, valid, max_gap=3)
    assert st[0] == MISSING and st[19] == MISSING          # leading / trailing stay missing
    assert st[5] == st[6] == INTERPOLATED                   # short gap filled
    assert np.all(st[10:17] == MISSING)                     # long gap stays missing
    np.testing.assert_allclose(f[5], 6.0) and np.testing.assert_allclose(f[6], 7.0)
    assert np.isnan(f[12]).all()                            # not zero-filled
    assert st[1] == OBSERVED


def test_normalise_before_velocity_is_translation_and_scale_invariant():
    L = BodyLayout()
    rng = np.random.default_rng(0)
    T = 30
    x = np.repeat(tpose()[None], T, 0) + rng.normal(0, 0.01, (T, 33, 3)).astype(np.float32)
    present = np.ones(T, bool)
    y = L.from_mediapipe(x)
    v1, _ = velocity(normalise(y, L, present)[0], present)
    v2, _ = velocity(normalise(3.0 * y + 5.0, L, present)[0], present)
    np.testing.assert_allclose(v1, v2, atol=1e-5)


def test_velocity_masked_across_gaps():
    y = np.arange(10, dtype=np.float32)[:, None, None] * np.ones((10, 2, 3), np.float32)
    present = np.ones(10, bool)
    present[4] = False
    v, ok = velocity(y, present)
    assert ok.shape == (10, 2)
    assert not ok[0].any() and not ok[4].any() and not ok[5].any() and ok[6].all()
    assert np.all(v[5] == 0) and np.all(v[6] == 1)
    y2 = y.copy()
    y2[7, 1] = np.nan                                       # one joint missing in one frame
    v2, ok2 = velocity(y2, present)
    assert ok2[7, 0] and not ok2[7, 1] and not ok2[8, 1] and ok2[9, 1]
    assert np.all(v2[7, 1] == 0) and np.all(v2[7, 0] == 1)


def test_normalise_falls_back_to_mid_shoulder_plus_offset():
    L = BodyLayout()
    T = 20
    y = L.from_mediapipe(np.repeat(tpose()[None], T, 0)).copy()
    y[:, :] += np.linspace(0, 1, T)[:, None, None]          # person moves sideways
    lower = [L.index(n) for n in L.names if n.endswith(("hip", "knee", "ankle", "heel",
                                                         "foot_index"))]
    y[5:9, lower] = np.nan                                  # hips masked in 4 frames
    out, scale, info = normalise(y, L, np.ones(T, bool))
    assert info["centre"] == "mid_hip" and info["fallback_frames"] == 4
    neck = L.index("mid_shoulder")
    np.testing.assert_allclose(out[5:9, neck], np.broadcast_to(out[0, neck], (4, 3)),
                               atol=1e-5)                   # same frame of reference
    assert np.isnan(out[5:9, L.center]).all() and np.isfinite(out[5:9, neck]).all()
    y[:, lower] = np.nan                                    # no hips at all in the clip
    out2, scale2, info2 = normalise(y, L, np.ones(T, bool))
    assert info2["centre"] == "mid_shoulder" and info2["scale_unit"] == "shoulder_width"
    np.testing.assert_allclose(out2[:, neck], 0, atol=1e-6)


def test_savgol_does_not_leak_masked_joint():
    rng = np.random.default_rng(2)
    y = rng.normal(size=(30, 3, 3)).astype(np.float32)
    y[10:14, 1] = np.nan
    out = savgol(y, np.ones(30, bool))
    assert np.isnan(out[10:14, 1]).all()
    assert np.isfinite(out[:10, 1]).all() and np.isfinite(out[14:, 1]).all()
    assert np.isfinite(out[:, [0, 2]]).all()


def test_smoothers_keep_shape_and_gaps():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(40, 5, 3)).astype(np.float32)
    present = np.ones(40, bool)
    present[18:22] = False
    y[~present] = np.nan
    for out in (savgol(y, present), one_euro(y, present)):
        assert out.shape == y.shape
        assert np.isnan(out[~present]).all() and np.isfinite(out[present]).all()
        assert out[present].std() <= y[present].std() + 1e-6


@pytest.mark.parametrize("smoothing", ["none", "savgol", "one_euro"])
@pytest.mark.parametrize("hands", [False, True])
def test_preprocess_clip_shapes(smoothing, hands):
    T = 50
    x = np.repeat(tpose()[None], T, 0)
    valid = np.ones(T, bool)
    valid[10:13] = False
    valid[30:45] = False
    x[~valid] = np.nan
    out = preprocess_clip(x, valid, PreprocessConfig(include_hands=hands, smoothing=smoothing))
    V = out["layout"].num_joints
    for k in ("joints", "velocity", "bones"):
        assert out[k].shape == (T, V, 3) and np.isfinite(out[k]).all()
    assert out["mask"][11] and not out["mask"][35]
    assert np.all(out["joints"][35] == 0)                   # NaN -> 0 only at the end
    assert out["joint_mask"].shape == (T, V) and not out["joint_mask"][35].any()
    assert out["bone_mask"].shape == (T, V) and out["velocity_mask"].shape == (T, V)
    np.testing.assert_allclose(out["joints"][0, out["layout"].center], 0, atol=1e-6)


def test_window_dataset_mirror_swaps_masks():
    import torch
    from src.research.dataset_v2 import WindowDataset
    L = BodyLayout()
    T, V = 70, L.num_joints
    rng = np.random.default_rng(0)
    clip = {k: rng.normal(size=(T, V, 3)).astype(np.float32)
            for k in ("joints", "velocity", "bones")}
    jm = np.ones((T, V), bool)
    jm[:, L.index("left_knee")] = False                     # left knee masked everywhere
    clip.update(mask=np.ones(T, bool), joint_mask=jm, velocity_mask=jm.copy(),
                bone_mask=jm.copy())
    ds = WindowDataset({"c/x": clip}, ["c/x"], {"c/x": 0}, L, win=60, stride=60,
                       train=True, mirror_p=1.0)
    x, y, ci = ds[0]
    assert tuple(x.shape) == (3, 4, 60, V, 1) and isinstance(x, torch.Tensor)
    m = x[0, 3, :, :, 0].numpy()                            # joint-mask channel
    assert (m[:, L.index("right_knee")] == 0).all() and (m[:, L.index("left_knee")] == 1).all()
