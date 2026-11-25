"""Quality gate, person selection and imbalance tools."""
import numpy as np
import pytest
import torch

from src.research.imbalance import (FocalLoss, effective_number_weights,
                                    inverse_frequency_weights, make_criterion_and_sampler)
from src.research.quality import (QualityConfig, build_tracks, dedupe, quality_gate,
                                  select_exerciser, TrackConfig)


def walking_clip(T=40, seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((33, 2), np.float32)
    base[[11, 12, 23, 24]] = [[0.45, 0.3], [0.55, 0.3], [0.46, 0.6], [0.54, 0.6]]
    base[[13, 14, 15, 16]] = [[0.42, 0.45], [0.58, 0.45], [0.41, 0.58], [0.59, 0.58]]
    base[[25, 26, 27, 28]] = [[0.46, 0.75], [0.54, 0.75], [0.46, 0.9], [0.54, 0.9]]
    img = np.repeat(base[None], T, 0) + rng.normal(0, 0.002, (T, 33, 2)).astype(np.float32)
    world = np.concatenate([img - 0.5, np.zeros((T, 33, 1), np.float32)], -1)
    vis = np.full((T, 33), 0.9, np.float32)
    return img, vis, world, np.ones(T, bool)


def test_gate_accepts_clean_clip():
    ok, r, joint_ok, lower = quality_gate(*walking_clip())
    assert ok.all() and not any(v.any() for v in r.values())
    assert joint_ok.all() and not lower.any()


def test_offscreen_hips_mask_lower_body_but_keep_frame():
    img, vis, world, p = walking_clip()
    img[8:12, 23:33, 1] += 0.6                   # hips..feet below the image
    vis[8:12, 23:33] = 0.1
    ok, r, joint_ok, lower = quality_gate(img, vis, world, p)
    assert ok[8:12].all() and lower[8:12].all() and not lower[:8].any()
    assert not joint_ok[8:12, 23:33].any() and joint_ok[8:12, 11:17].all()
    assert not r["out_of_frame"][8:12].any()


def test_gate_rejects_each_failure_type():
    img, vis, world, p = walking_clip()
    img[5, [11, 12]] += 1.0                      # shoulders off-screen
    img[10] = 0.5 + (img[10] - 0.5) * 0.05       # tiny person
    vis[15, [11, 12, 23, 24]] = 0.05             # invisible torso
    world[20, 13] = world[20, 11] + 5 * (world[20, 13] - world[20, 11])   # long arms
    world[20, 14] = world[20, 12] + 5 * (world[20, 14] - world[20, 12])
    world[20, 25] = world[20, 23] + 5 * (world[20, 25] - world[20, 23])
    img[30] = img[30][::-1].copy()               # garbage pose for one frame (spike)
    ok, r, joint_ok, _ = quality_gate(img, vis, world, p)
    assert r["out_of_frame"][5] and r["tiny"][10] and r["low_visibility"][15]
    assert not joint_ok[[5, 10, 15, 20, 30]].any()          # rejected frames: no joints
    assert r["bone_outlier"][20] and r["spike"][30]
    assert not ok[[5, 10, 15, 20, 30]].any() and ok[[0, 25, 39]].all()


def test_gate_never_accepts_missing_frames():
    img, vis, world, p = walking_clip()
    p[3:6] = False
    ok, _, joint_ok, _ = quality_gate(img, vis, world, p)
    assert not ok[3:6].any() and not joint_ok[3:6].any()


def person(img, vis=0.9):
    span = img.max(0) - img.min(0)
    return {"img": img.astype(np.float32), "vis": np.full(33, vis, np.float32),
            "world": np.zeros((33, 3), np.float32), "area": float(span[0] * span[1])}


def test_exerciser_track_beats_static_bystander_despite_detector_order():
    """Exerciser (moving arms, mid-size) vs larger static bystander. MediaPipe's
    pose order flips; the chosen track must stay on the exerciser and frames
    where only the bystander is seen must become missing (-1)."""
    base = walking_clip(1)[0][0]
    T = 40
    frames = []
    for t in range(T):
        ex = base.copy()
        ex[[15, 16], 1] -= 0.1 * np.sin(t / 3)          # arms move (exercise)
        by = (base - 0.5) * 1.3 + [0.5, 0.5]            # bigger, static person ...
        by[:, 0] += 0.45                                # ... standing to the side
        cs = [person(ex), person(by)] if t % 2 else [person(by), person(ex)]
        if t in (20, 21):
            cs = [person(by)]                           # exerciser not detected
        frames.append(cs)
    choice, info = select_exerciser(frames)
    for t in range(T):
        if t in (20, 21):
            assert choice[t] == -1
        else:
            chosen = frames[t][choice[t]]["img"]
            assert np.allclose(chosen[11], frames[t][0 if t % 2 else 1]["img"][11])
    assert info["n_tracks"] == 2


def test_duplicates_merged_and_track_survives_short_gap():
    a = person(walking_clip(1)[0][0])
    dup = person(walking_clip(1)[0][0] + 0.005, vis=0.5)
    assert dedupe([dup, a], TrackConfig()) == [1]        # keep the more visible one
    frames = [[a]] * 3 + [[]] * 5 + [[a]] * 3            # 5-frame gap < max_gap
    assert len(build_tracks(frames)) == 1


def test_weights():
    c = np.array([44, 6, 20])
    w = inverse_frequency_weights(c)
    assert w[1] > w[2] > w[0] and np.isclose(w.mean(), 1)
    e = effective_number_weights(c, 0.9)
    assert e[1] > e[0] and np.isclose(e.mean(), 1)


def test_focal_equals_ce_at_gamma_zero():
    logits, y = torch.randn(8, 5), torch.randint(0, 5, (8,))
    assert torch.isclose(FocalLoss(0.0)(logits, y),
                         torch.nn.functional.cross_entropy(logits, y), atol=1e-6)


def test_one_correction_only_and_sampler_balances():
    y = np.array([0] * 90 + [1] * 10)
    crit, sampler, info = make_criterion_and_sampler("balanced_sampler", y, 2)
    assert crit.weight is None                  # no weighted CE on top of the sampler
    drawn = y[list(iter(sampler))]
    assert 0.35 < drawn.mean() < 0.65
    crit, sampler, info = make_criterion_and_sampler("weighted_ce_inv", y, 3)
    assert sampler is None and crit.weight is not None
    assert info["classes_absent_in_train"] == [2]
    with pytest.raises(ValueError):
        make_criterion_and_sampler("weighted_ce_and_sampler", y, 2)
