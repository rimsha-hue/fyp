"""The /ws/demo protocol around start and stop, with a fake model and pose (no data needed)."""
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from demo_app.backend import app as A
from demo_app.backend.pose import PoseResult
from src.live.cycle_counter import config

FRAME = struct.Struct("<dI")
CLASSES = sorted(config()["exercises"])


class FakeStream:
    still_thr, still_vis, stable_need = 0.08, 0.5, 3
    first_t, voted_run = None, (None, 0)

    def __init__(self, rec):
        self.state = {"status": "warming", "label": None, "conf": 0.0, "top3": [], "stable": False, "raw": None}

    def reset(self):
        pass

    def add(self, *a):
        pass

    def due(self, t):
        return False


@pytest.fixture
def ws(monkeypatch, tmp_path):
    from demo_app.backend import curl_report, run_log, session
    monkeypatch.setenv("COACH_FORM", "1")
    monkeypatch.setattr(session, "StreamRecognizer", FakeStream)
    monkeypatch.setattr(run_log, "DIR", tmp_path)
    monkeypatch.setattr(curl_report, "DIR", tmp_path)
    rec = SimpleNamespace(classes=CLASSES, model_version="fake", device="cpu", win=60, target_fps=30.0)
    from concurrent.futures import ThreadPoolExecutor
    from tests.test_live_fixes import curl
    t = iter(range(10 ** 6))

    def detect(_):
        W, I, V = curl(next(t) / 15)
        return PoseResult(True, I, V, W, 1, 640, 480)
    A.STATE.update(rec=rec, rec_r3b=rec, pose=SimpleNamespace(detect_jpeg=detect, size=1), pose_exec=ThreadPoolExecutor(1))
    api = FastAPI()
    api.websocket("/ws/demo")(A.ws_demo)
    with TestClient(api).websocket_connect("/ws/demo?reps=r3b") as w:
        yield w
    A.STATE.clear()


def until(w, kind, n=400):
    for _ in range(n):
        m = json.loads(w.receive_text())
        if m["type"] == kind:
            return m
    raise AssertionError(f"no {kind}")


def test_a_set_whose_start_was_lost_is_asked_for_again(ws):
    ws.send_bytes(FRAME.pack(0.0, 1) + b"x")
    assert until(ws, "need_start")["set_id"] == 1


def test_a_whole_set_ends_with_a_summary_a_log_and_a_report(ws):
    ws.send_text(json.dumps({"type": "start", "mode": "target", "target": "barbell_biceps_curl", "source": "webcam", "set_id": 1,
                             "log": True}))
    ws.send_text(json.dumps({"type": "go"}))
    cues, counts = [], []
    for i in range(125):
        ws.send_bytes(FRAME.pack(i / 15, 1) + b"x")
        m = until(ws, "frame")
        cues += [m["cue"]] if m["cue"] else []
        counts.append(m["reps"])
    ws.send_text(json.dumps({"type": "stop"}))
    s = until(ws, "summary")
    assert s["reps"] == s["reps_new"]["count"] == 4 and counts[-1] == 4 and counts == sorted(counts)
    assert s["curl"]["counts"]["valid_full"] == 4 and s["log"] and s["curl"]["html"]
    json.dumps(s, allow_nan=False)                     # a browser refuses NaN
