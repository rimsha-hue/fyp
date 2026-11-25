"""Demo pipeline vs evaluation code on a saved dev clip (fold-2 validation).

1. pose:      the demo's MediaPipe step on the saved frame JPGs reproduces the
              skeletons_v2 JSON (pose[0] image + world landmarks).
2. preprocess: the demo's whole-clip path (clip_from_pose0) on the JSON landmarks
              equals dataset_v2.build_clip (and the training cache, if present).
3. model:     demo pose -> demo clip -> demo windows -> demo forward gives the
              same window logits and clip prediction as
              scripts/train_research.predict on WindowDataset (the eval code).
4. streaming: (REPORT, not asserted bit-exact) the live rolling-buffer path vs
              the eval windows, on every fold-2 validation clip, at the clip's
              native fps and at a simulated 13 fps (measured heavy-model CPU rate).
Runs the model on cuda:0. Writes demo_app/tests/reports/parity_report.json.

  .venv\\Scripts\\python.exe -m pytest demo_app/tests/test_parity.py -s
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from demo_app.backend import DEMO, REPO
from demo_app.backend.pose import PosePool, check_against_training
from demo_app.backend.recognizer import Recognizer, StreamRecognizer
from demo_app.backend.settings import demo_config
from src.research.dataset_v2 import WindowDataset, build_clip
from src.research.quality import gate_clip, load_candidates

import train_research  # scripts/train_research.py (eval code), imported unchanged

CLIP = "squat/squat_20"            # fold-2 validation clip (also the squat reference clip)
REPORT = DEMO / "tests/reports/parity_report.json"
RESULTS: dict = {}


@pytest.fixture(scope="module")
def rec():
    r = Recognizer(device="cuda:0")
    assert r.device.type == "cuda", "parity test was approved to run on cuda:0"
    return r


@pytest.fixture(scope="module")
def data():
    dc = demo_config()["data"]
    man = pd.read_csv(REPO / dc["manifest"], dtype={"subject_id": str})
    split = json.loads((REPO / dc["split"]).read_text(encoding="utf-8"))
    val = split["folds"][dc["fold"]]["val"]
    assert CLIP in val and CLIP not in split["test"]
    return man, split, val


@pytest.fixture(scope="module")
def demo_pose():
    """Run the demo's pose step on the saved frames of CLIP (in memory)."""
    pool = PosePool(workers=1)
    files = sorted((REPO / "data/processed/frames" / CLIP).glob("frame_*.jpg"))
    assert files, "frames missing"
    out = [pool.detect_bgr(cv2.imread(str(f))) for f in files]
    return out


def test_pose_settings_match_training():
    info = check_against_training(REPO / demo_config()["data"]["skeletons_root"], CLIP)
    RESULTS["pose_settings"] = info


def test_pose_matches_saved_skeletons(demo_pose):
    cands = load_candidates(REPO / demo_config()["data"]["skeletons_root"] / CLIP)
    assert len(cands) == len(demo_pose)
    pres_json = np.array([bool(c) for c in cands])
    pres_demo = np.array([p.present for p in demo_pose])
    assert (pres_json == pres_demo).all(), "pose present/missing differs"
    d_img, d_world = [], []
    for c, p in zip(cands, demo_pose):
        if c:
            d_img.append(np.abs(c[0]["img"] - p.img).max())
            d_world.append(np.nanmax(np.abs(c[0]["world"] - p.world)))
    RESULTS["pose"] = {"clip": CLIP, "frames": len(cands), "present": int(pres_json.sum()),
                       "max_abs_diff_image": float(max(d_img)),
                       "max_abs_diff_world_m": float(max(d_world))}
    assert max(d_img) < 1e-4 and max(d_world) < 1e-4


def test_preprocess_matches_build_clip(rec, data):
    man = data[0]
    fps = float(man.set_index("name").loc[CLIP, "effective_fps"])
    ref = build_clip(CLIP, fps, rec.dcfg, REPO)                  # training clip builder
    g = gate_clip(REPO / rec.dcfg.skeletons_root / CLIP, rec.dcfg.quality, selection="pose0")
    mine = rec.clip_from_pose0(g["world"], g["present"], fps)
    for k in mine:
        np.testing.assert_array_equal(mine[k], ref[k], err_msg=k)
    cache = (REPO / rec.run["args"]["cache_root"] / rec.dcfg.key()
             / (CLIP.replace("/", "__") + ".npz"))
    if cache.exists():                                          # read-only check
        z = np.load(cache)
        for k in mine:
            np.testing.assert_allclose(mine[k], z[k], atol=1e-6, err_msg=f"cache {k}")
    RESULTS["preprocess"] = {"identical_to_build_clip": True,
                             "training_cache_checked": cache.exists()}


def test_model_matches_eval_code(rec, data, demo_pose):
    man = data[0]
    fps = float(man.set_index("name").loc[CLIP, "effective_fps"])
    cls = man.set_index("name").loc[CLIP, "class"]
    # eval code path: build_clip -> WindowDataset (as val_ds) -> train_research.predict
    clip_ref = build_clip(CLIP, fps, rec.dcfg, REPO)
    ds_ref = WindowDataset(clips={CLIP: clip_ref}, names=[CLIP],
                           labels={CLIP: rec.classes.index(cls)}, layout=rec.layout,
                           win=rec.win, stride=rec.stride, max_windows=None, train=False)
    _, clip_logits_ref, _, wl_ref, _ = train_research.predict(rec.net, ds_ref, rec.device)
    # demo path: demo MediaPipe -> clip_from_pose0 -> demo windows -> demo forward
    world = np.stack([p.world if p.present else np.full((33, 3), np.nan, np.float32)
                      for p in demo_pose])
    present = np.array([p.present for p in demo_pose])
    ds = rec.dataset(rec.clip_from_pose0(world, present, fps))
    wl = rec.window_logits(ds, single=True)     # first model, no mirror = eval code
    assert wl.shape == wl_ref.shape
    diff = float(np.abs(wl - wl_ref).max())
    pred_ref = rec.classes[int(clip_logits_ref[0].argmax())]
    pred = rec.classes[int(wl.mean(0).argmax())]
    RESULTS["model"] = {"clip": CLIP, "true": cls, "windows": int(len(wl)),
                        "max_abs_logit_diff": diff,
                        "window_argmax_equal": bool((wl.argmax(1) == wl_ref.argmax(1)).all()),
                        "clip_pred_eval": pred_ref, "clip_pred_demo": pred,
                        "device": str(rec.device)}
    assert diff < 1e-3
    assert (wl.argmax(1) == wl_ref.argmax(1)).all()
    assert pred == pred_ref


def _stream_clip(rec, world, present, vis, fps_src, fps_sim, eval_wl, threshold, speeds):
    """Feed one clip frame by frame into StreamRecognizer; compare each raw
    prediction with the eval window whose end time is nearest. The not-moving
    RULE is switched off here so the numbers measure the model path only; the
    window speeds it would have used are collected in `speeds`."""
    sr = StreamRecognizer(rec)
    sr.still_thr = 0.0
    T = len(present)
    t_src = np.arange(T) / fps_src
    keep = np.ones(T, bool)
    if fps_sim and fps_sim < fps_src:                  # drop frames like a slow pose step
        nxt, keep[:] = 0.0, False
        for i, t in enumerate(t_src):
            if t + 1e-9 >= nxt:
                keep[i], nxt = True, nxt + 1.0 / fps_sim
    out = []
    ends = (np.array(eval_wl["starts"]) + rec.win - 1) / rec.target_fps
    for i in np.where(keep)[0]:
        t = float(t_src[i])
        sr.add(t, bool(present[i]), world[i] if present[i] else None, vis[i])
        if sr.due(t):
            st = sr.predict(t, threshold)
            if st["status"] != "ok" or len(ends) == 0:
                continue
            if st.get("speed") is not None:
                speeds.append(st["speed"])
            j = int(np.abs(ends - t).argmin())
            if abs(ends[j] - t) > 0.26:
                continue
            out.append((st["raw"], rec.classes[int(eval_wl["logits"][j].argmax())]))
    return out


def test_streaming_agreement_report(rec, data):
    man, split, val = data
    fps_of = dict(zip(man.name, man.effective_fps))
    cls_of = dict(zip(man.name, man["class"]))
    thr = float(demo_config()["ui"]["threshold"])
    rows = {"native": [], "13fps": []}
    speeds = {"native": [], "13fps": []}
    for name in val:
        clip = build_clip(name, float(fps_of[name]), rec.dcfg, REPO)
        ds = rec.dataset(clip)
        if len(ds) == 0:
            continue
        ewl = {"starts": [s for _, s in ds.items], "logits": rec.window_logits(ds)}
        g = gate_clip(REPO / rec.dcfg.skeletons_root / name, rec.dcfg.quality, selection="pose0")
        for tag, sim in (("native", None), ("13fps", 13.0)):
            for live, ev in _stream_clip(rec, g["world"], g["present"], g["vis"],
                                         float(fps_of[name]), sim, ewl, thr, speeds[tag]):
                rows[tag].append((name, cls_of[name], live, ev))
    rep = {}
    for tag, r in rows.items():
        if not r:
            continue
        df = pd.DataFrame(r, columns=["clip", "true", "live", "eval"])
        rep[tag] = {"clips": int(df["clip"].nunique()), "predictions": int(len(df)),
                    "agree_with_eval_window_pct": round(100 * float((df.live == df["eval"]).mean()), 1),
                    "live_correct_pct": round(100 * float((df.live == df.true).mean()), 1),
                    "eval_window_correct_pct": round(100 * float((df["eval"] == df.true).mean()), 1),
                    # how often the not-moving RULE would fire on these real exercise windows
                    "rule_not_moving_pct": round(100 * float(np.mean(
                        np.array(speeds[tag]) < float(demo_config()["stream"]["not_moving"]["threshold"]))), 2)}
    RESULTS["streaming"] = rep
    RESULTS["streaming_note"] = ("raw (unvoted) live predictions vs the eval window with the "
                                 "nearest end time (within 0.26 s); fold-2 validation clips; "
                                 "landmarks from skeletons_v2 JSON; reported, not asserted")
    assert rep["native"]["agree_with_eval_window_pct"] > 50, "streaming path badly broken"


def teardown_module(module):
    if RESULTS:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
        print("\n" + json.dumps(RESULTS, indent=2))
