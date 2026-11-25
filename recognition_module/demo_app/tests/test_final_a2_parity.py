"""final_a2 in the stream vs the offline option (d) code, on 3 dev clips (Stage 11 R1).

For each clip:
  offline  dataset_v2.build_clip -> WindowDataset (stride 1, eval windows) -> for each seed the model
           loaded by scripts/eval_test_final.window_net -> scripts/eval_tta.window_logits (plain + mirror)
           -> scripts/eval_tta.option_logits("d") = mean over seeds of (plain + mirror) / 2.
  stream   Recognizer(mode="final_a2") -> gate_clip pose0 -> clip_from_pose0 -> last_window -> logits().
The window ending at the last frame is compared: max abs logit diff < 1e-4.
Also: logits with return_features=True are bit-identical to logits without, and the feature map is
(1, 128, 15). Runs on CPU (no GPU). Writes demo_app/tests/reports/final_a2_parity.json.

  .venv\\Scripts\\python.exe -m pytest demo_app/tests/test_final_a2_parity.py -s
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from demo_app.backend import DEMO, REPO
from demo_app.backend.recognizer import Recognizer
from src.research.dataset_v2 import WindowDataset, build_clip
from src.research.quality import gate_clip

import eval_test_final  # scripts/ (on sys.path via demo_app.backend.recognizer), imported unchanged
import eval_tta

CLIPS = ["squat/squat_6", "barbell_biceps_curl/barbell biceps curl_45",
         "tricep_pushdown/new_tricep_vbar_side_01"]
SPLIT = REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json"
MANIFEST = REPO / "results/stage_6_sgkf_split/manifest_dev_v3.csv"
REPORT = DEMO / "tests/reports/final_a2_parity.json"
TOL = 1e-4
RESULTS: dict = {}


@pytest.fixture(scope="module")
def rec():
    return Recognizer(mode="final_a2", device="cpu")


@pytest.fixture(scope="module")
def offline_nets():
    return {s: eval_test_final.window_net("efficientgcn", s, torch.device("cpu"))[0] for s in (0, 1)}


@pytest.fixture(scope="module")
def man():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev = {n for f in split["folds"] for n in f["val"]}
    assert set(CLIPS) <= dev and not set(CLIPS) & set(split["test"]), "dev clips only"
    return pd.read_csv(MANIFEST, dtype={"subject_id": str}).drop_duplicates("name").set_index("name")


def test_final_a2_identity(rec):
    assert rec.mode == "final_a2" and len(rec.nets) == 2 and rec.mirror_tta
    assert rec.sha256 == [eval_test_final.CKPT[("efficientgcn", s)] for s in (0, 1)]
    assert all(r["cache_key"] == "b2061fd1bf37" for r in rec.runs)
    assert rec.model_version == "final_a2:4bd0704b:6aa30435"
    RESULTS["model_version"] = rec.model_version


@pytest.mark.parametrize("name", CLIPS)
def test_stream_matches_option_d(rec, offline_nets, man, name):
    fps = float(man.loc[name, "effective_fps"])
    cls = man.loc[name, "class"]
    # offline option (d)
    clip = build_clip(name, fps, rec.dcfg, REPO)
    ds = WindowDataset(clips={name: clip}, names=[name], labels={name: rec.classes.index(cls)},
                       layout=rec.layout, win=rec.win, stride=1, max_windows=None, train=False)
    runs = {}
    for s, net in offline_nets.items():
        plain, mirr = eval_tta.window_logits(net, ds, rec.layout)
        runs[(s, 0, 1)] = {"clip": np.array([name] * len(ds)), "start": np.array([st for _, st in ds.items]),
                           "plain": plain, "mirror": mirr}
    r0, Ld = eval_tta.option_logits("d", "ens", 0, runs, 15, 1)
    T = len(clip["mask"])
    last = int(np.where(r0["start"] == T - rec.win)[0][0])
    ref = Ld[last]
    # stream path
    g = gate_clip(REPO / rec.dcfg.skeletons_root / name, rec.dcfg.quality, selection="pose0")
    xw = rec.last_window(rec.clip_from_pose0(g["world"], g["present"], fps))
    assert xw is not None
    L = rec.logits(xw[None])
    L2, F = rec.logits(xw[None], return_features=True)
    diff = float(np.abs(L[0] - ref).max())
    RESULTS[name] = {"class": cls, "frames": int(T), "windows_offline": int(len(ds)),
                     "last_window_start": int(T - rec.win), "max_abs_logit_diff": diff,
                     "pred_stream": rec.classes[int(L[0].argmax())], "pred_offline": rec.classes[int(ref.argmax())],
                     "features_shape": list(F.shape),
                     "logits_bit_identical_with_features": bool(np.array_equal(L, L2))}
    assert np.array_equal(L, L2), "return_features changed the logits"
    assert F.shape == (1, 128, 15)
    assert diff < TOL, diff


def teardown_module(module):
    if RESULTS:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
        print("\n" + json.dumps(RESULTS, indent=2))
