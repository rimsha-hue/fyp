"""Visibility-aware input: hidden low-visibility joints and the lower-body drop augmentation
(synthetic data only)."""
import hashlib
import json
from dataclasses import asdict

import numpy as np

from src.research.dataset_v2 import AugConfig, DataConfig, WindowDataset, drop_lower_body
from src.research.preprocess import PreprocessConfig, preprocess_clip
from src.research.skeleton_layout import MP


def moving(T=60, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.3, (1, 33, 3))
    x = base + 0.05 * np.sin(np.arange(T) / 5)[:, None, None] * rng.normal(1, 0.2, (1, 33, 3))
    return x.astype(np.float32), np.ones(T, bool)


def test_key_unchanged_when_off():
    c = DataConfig()
    d = asdict(c)
    d["pre"].pop("fps")
    d.pop("vis_threshold")
    d.pop("vis_scope")
    old = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]
    assert c.key() == old
    assert c.key() == DataConfig(vis_scope="all").key()              # scope ignored when off
    keys = {DataConfig(vis_threshold=0.5).key(), DataConfig(vis_threshold=0.5, vis_scope="all").key()}
    assert len(keys) == 2 and old not in keys


def write_clip(d, T=40, vis=0.1):
    """Synthetic v2-format clip: every joint of every frame has visibility `vis`."""
    from src.pipeline.extract_frame_skeletons import LANDMARK_NAMES
    x, _ = moving(T)
    d.mkdir(parents=True)
    for t in range(T):
        j = {n: {"x": float(0.5 + 0.1 * x[t, k, 0]), "y": float(0.5 + 0.1 * x[t, k, 1]),
                 "z": 0.0, "visibility": vis} for k, n in enumerate(LANDMARK_NAMES)}
        w = {n: {"x": float(x[t, k, 0]), "y": float(x[t, k, 1]), "z": float(x[t, k, 2]),
                 "visibility": vis} for k, n in enumerate(LANDMARK_NAMES)}
        (d / f"frame_{t:06d}.json").write_text(json.dumps(
            {"frame": f"frame_{t:06d}.jpg", "width": 100, "height": 100, "has_pose": True,
             "num_poses_detected": 1, "joints": j, "world_joints": w}), encoding="utf-8")


def test_upper_body_never_hidden(tmp_path):
    from src.research.dataset_v2 import build_clip, lower_body_idx
    write_clip(tmp_path / "skel" / "a" / "c1")
    pre = PreprocessConfig(target_fps=30.0)
    base = build_clip("a/c1", 30.0, DataConfig(str(tmp_path / "skel"), pre=pre), tmp_path)
    low = build_clip("a/c1", 30.0, DataConfig(str(tmp_path / "skel"), pre=pre,
                                             vis_threshold=0.5), tmp_path)
    every = build_clip("a/c1", 30.0, DataConfig(str(tmp_path / "skel"), pre=pre,
                                               vis_threshold=0.5, vis_scope="all"), tmp_path)
    from src.research.skeleton_layout import BodyLayout
    L = BodyLayout(True, False)
    li = lower_body_idx(L)
    up = np.setdiff1d(np.arange(len(L.names)), li)
    assert len(li) == 11 and base["joint_mask"].all()
    assert low["joint_mask"][:, up].all() and not low["joint_mask"][:, li].any()
    assert np.array_equal(low["joints"][:, up], base["joints"][:, up])     # upper untouched
    assert not every["joint_mask"].any()


def test_no_hide_is_identical():
    x, v = moving()
    a = preprocess_clip(x, v, PreprocessConfig())
    b = preprocess_clip(x, v, PreprocessConfig(), hide33=np.zeros((len(x), 33), bool))
    for k in ("joints", "velocity", "bones", "joint_mask", "velocity_mask", "bone_mask"):
        assert np.array_equal(a[k], b[k]), k


def test_hidden_joint_zero_in_jvb_and_rest_unchanged():
    x, v = moving()
    hide = np.zeros((len(x), 33), bool)
    hide[20:30, MP["left_wrist"]] = True
    a = preprocess_clip(x, v, PreprocessConfig())
    b = preprocess_clip(x, v, PreprocessConfig(), hide33=hide)
    w = a["layout"].index("left_wrist")
    assert np.all(b["joints"][20:30, w] == 0) and not b["joint_mask"][20:30, w].any()
    assert not b["velocity_mask"][20:31, w].any() and np.all(b["velocity"][20:31, w] == 0)
    assert not b["bone_mask"][20:30, w].any() and np.all(b["bones"][20:30, w] == 0)
    assert b["joint_mask"][:20, w].all() and b["joint_mask"][30:, w].all()
    other = np.ones(a["joints"].shape[1], bool)
    other[w] = False
    assert np.array_equal(a["joints"][:, other], b["joints"][:, other])
    assert a["torso_scale"] == b["torso_scale"] and a["normalise_info"] == b["normalise_info"]


def test_hidden_hip_hides_mid_hip_and_torso_bone_but_keeps_centre():
    x, v = moving()
    hide = np.zeros((len(x), 33), bool)
    hide[:, MP["left_hip"]] = True
    a = preprocess_clip(x, v, PreprocessConfig())
    b = preprocess_clip(x, v, PreprocessConfig(), hide33=hide)
    L = b["layout"]
    for n in ("left_hip", "mid_hip"):
        assert not b["joint_mask"][:, L.index(n)].any()
    assert b["joint_mask"][:, L.index("right_hip")].all()
    assert not b["bone_mask"][:, L.index("mid_shoulder")].any()      # parent = mid_hip
    assert a["torso_scale"] == b["torso_scale"]                       # normalised before hiding
    ok = L.index("left_knee")
    assert np.array_equal(a["joints"][:, ok], b["joints"][:, ok])


def test_hide_follows_resampling_25_to_30_fps():
    T, src = 50, 25.0
    x, v = moving(T)
    hide = np.zeros((T, 33), bool)
    hide[10:20, MP["left_wrist"]] = True
    b = preprocess_clip(x, v, PreprocessConfig(fps=src, target_fps=30.0), hide33=hide)
    w = b["layout"].index("left_wrist")
    h = hide[:, MP["left_wrist"]]
    pos = np.arange(len(b["mask"])) / 30.0 * src
    lo = np.floor(pos + 1e-9).astype(int)
    frac = pos - lo
    hi = np.minimum(lo + 1, T - 1)
    expect = np.where(frac > 1e-6, h[lo] | h[hi], h[lo])
    assert np.array_equal(~b["joint_mask"][:, w], expect)


def make_ds(label, train, aug=None):
    x, v = moving(80)
    c = preprocess_clip(x, v, PreprocessConfig())
    return WindowDataset(clips={"a/1": c}, names=["a/1"], labels={"a/1": label},
                         layout=c["layout"], win=60, stride=10, train=train, mirror_p=0.0,
                         seed=3, aug=aug)


def test_drop_lower_body_only_lower_joints_and_their_bones():
    ds = make_ds(0, train=False)
    L = ds.layout
    x = ds[0][0].numpy()[..., 0]                                     # (3, 4, T, V)
    br = [x[k, :3].transpose(1, 2, 0) for k in range(3)]
    ms = [x[k, 3] for k in range(3)]
    b2, m2 = drop_lower_body(br, ms, L)
    low = [L.index(n) for n in L.names if any(w in n for w in ("hip", "knee", "ankle", "heel", "foot"))]
    assert len(low) == 11
    keep = [i for i in range(len(L.names)) if i not in low]
    for k in range(2):
        assert np.all(b2[k][:, low] == 0) and np.all(m2[k][:, low] == 0)
        assert np.array_equal(b2[k][:, keep], br[k][:, keep])
    ms_i = L.index("mid_shoulder")
    assert np.all(m2[2][:, ms_i] == 0)                              # torso bone uses mid_hip
    ls_i = L.index("left_shoulder")
    assert np.array_equal(b2[2][:, ls_i], br[2][:, ls_i]) and np.array_equal(m2[2][:, ls_i], ms[2][:, ls_i])


def test_lower_drop_training_only_and_listed_classes_only():
    aug = AugConfig(lower_drop_p=1.0, lower_drop_labels=(0,))
    L = make_ds(0, False).layout
    low = [L.index(n) for n in ("left_knee", "mid_hip", "right_foot_index")]
    tr = make_ds(0, True, aug)
    assert all(np.all(tr[i][0].numpy()[:, :, :, low] == 0) for i in range(len(tr)))
    for other in (make_ds(0, False, aug), make_ds(1, True, aug)):     # val / unlisted class
        ref = make_ds(other.labels[0], other.train)
        for i in range(len(other)):
            assert np.array_equal(other[i][0].numpy(), ref[i][0].numpy())
