"""Close-up ("unusable input") rule and front/back view rule (synthetic data)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "clip_input_checks", Path(__file__).resolve().parents[1] / "scripts/clip_input_checks.py")
cic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cic)


def gate(T=100, posed=100, hips_y=0.8, face=0.9, facing=True):
    img = np.full((T, 33, 2), 0.5, np.float32)
    img[:, [23, 24], 1] = hips_y
    img[:, 11, 0], img[:, 12, 0] = (0.6, 0.4) if facing else (0.4, 0.6)
    vis = np.full((T, 33), 0.9, np.float32)
    vis[:, [0, 2, 5]] = face
    present = np.zeros(T, bool)
    present[:posed] = True
    return {"present": present, "img": img, "vis": vis}


def test_unusable_needs_both_conditions():
    # hips off-screen in all posed frames, 50% no pose -> unusable
    assert cic.checks(gate(posed=50, hips_y=1.5), 0.15, 80, 40)["unusable_input"]
    # hips off-screen but few missing frames -> usable (normal upper-body framing)
    assert not cic.checks(gate(posed=90, hips_y=1.5), 0.15, 80, 40)["unusable_input"]
    # many missing frames but hips visible -> usable
    assert not cic.checks(gate(posed=50, hips_y=0.8), 0.15, 80, 40)["unusable_input"]
    # no pose at all -> unusable
    assert cic.checks(gate(posed=0), 0.15, 80, 40)["unusable_input"]


def test_front_back_rule():
    f = cic.checks(gate(face=0.9, facing=True), 0.15, 80, 40)
    b = cic.checks(gate(face=0.1, facing=False), 0.15, 80, 40)
    u = {"face_vis": 0.9, "lr_front": 0.5}
    assert cic.view_label("front_or_back", f["face_vis"], f["lr_front"]) == "front"
    assert cic.view_label("front_or_back", b["face_vis"], b["lr_front"]) == "back"
    assert cic.view_label("front_or_back", u["face_vis"], u["lr_front"]) == "uncertain"
    assert cic.view_label("side", 0.1, 0.0) == "side"          # other hints unchanged
