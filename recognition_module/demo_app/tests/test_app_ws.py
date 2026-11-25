"""WebSocket regression tests through the real app (lifespan loads MediaPipe +
the model on cuda:0; ~10 s). Numbers = /code-review finding numbers.

  .venv\\Scripts\\python.exe -m pytest demo_app/tests/test_app_ws.py
"""
from __future__ import annotations

import struct

import pytest
from fastapi.testclient import TestClient

from demo_app.backend import REPO
from demo_app.backend import app as app_module

JPEG = next((REPO / "data/processed/frames/squat/squat_20").glob("frame_*.jpg")).read_bytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app_module.app) as c:
        yield c


def frame(t: float, set_id: int) -> bytes:
    return struct.pack("<dI", t, set_id) + JPEG


@pytest.mark.parametrize("bad", [{"type": "threshold", "value": None},
                                 {"type": "threshold"},
                                 {"type": "threshold", "value": "abc"},
                                 {"type": "threshold", "value": 7},
                                 {"type": "start", "mode": "auto", "set_id": "x"},
                                 {"type": "start", "mode": "Auto"}])
def test_6_bad_control_message_keeps_socket(client, bad):
    with client.websocket_connect("/ws/demo") as ws:
        ws.send_json(bad)
        m = ws.receive_json()
        assert m["type"] == "error"
        # the connection still works afterwards
        ws.send_json({"type": "threshold", "value": 0.6})
        ws.send_json({"type": "start", "mode": "auto", "source": "webcam", "set_id": 3})
        ws.send_json({"type": "stop"})
        m = ws.receive_json()
        assert m["type"] == "summary" and m["set_id"] == 3


def test_frame_roundtrip_with_set_id(client):
    with client.websocket_connect("/ws/demo") as ws:
        ws.send_json({"type": "start", "mode": "auto", "source": "webcam", "set_id": 1})
        ws.send_bytes(frame(0.5, 1))
        m = ws.receive_json()
        assert m["type"] == "frame" and m["set_id"] == 1 and m["t"] == 0.5
        assert m["pose"] is not None


def test_8_frame_failure_is_reported(client, monkeypatch):
    def boom(_):
        raise RuntimeError("boom")

    monkeypatch.setattr(app_module.STATE["pose"], "detect_jpeg", boom)
    with client.websocket_connect("/ws/demo") as ws:
        ws.send_json({"type": "start", "mode": "auto", "source": "webcam", "set_id": 1})
        ws.send_bytes(frame(1.25, 1))
        m = ws.receive_json()
        assert m["type"] == "error" and m["t"] == 1.25 and "RuntimeError" in m["message"]
        ws.send_json({"type": "stop"})            # socket still alive
        assert ws.receive_json()["type"] == "summary"


# ------------------------------------------------- recognition contract: /ws and /api/recognize
# Dev clips only (both are in the final models' training data: these tests check plumbing, not accuracy).
CURL = "barbell_biceps_curl/barbell biceps curl_1"
VIDEO = REPO / "data/raw/videos/tricep Pushdown/tricep pushdown_1.mp4"


@pytest.fixture(scope="module")
def curl_frames(client):
    from src.inference.recognize import frames_from_skeleton_folder
    return frames_from_skeleton_folder(REPO / "data/processed/skeletons_v2_dev_v3" / CURL,
                                       app_module.api_rec(), 29.97)


def test_contract_ws_matches_file_api(client, curl_frames):
    """Skeleton frames over /ws give the same RecognitionEvents / SetEvents as recognize_skeleton."""
    from src.inference.recognize import recognize_skeleton
    ref = recognize_skeleton(curl_frames, app_module.api_rec(), clip_option_d=False)
    got = []
    with client.websocket_connect("/ws") as ws:
        for f in curl_frames:
            ws.send_json({"type": "frame", **f})
        ws.send_json({"type": "end"})
        while True:
            m = ws.receive_json()
            got.append(m)
            if m["type"] == "summary":
                break
    recs = [m for m in got if m["type"] == "recognition"]
    sets = [m for m in got if m["type"] == "set"]
    assert [m["type"] for m in got if m["type"] not in ("recognition", "set")] == ["summary"]
    assert len(recs) == len(ref["events"]) > 0
    for a, b in zip(recs, ref["events"]):
        assert (a["t"], a["status"], a["raw_label"], a["voted_label"], a["stable"]) == \
               (b["t"], b["status"], b["raw_label"], b["voted_label"], b["stable"])
        if a["probs"] is not None:
            assert max(abs(x - y) for x, y in zip(a["probs"], b["probs"])) < 1e-3
    assert [(s["kind"], s["set_id"], s["label"], s["reason"]) for s in sets] == \
           [(s["kind"], s["set_id"], s["label"], s["reason"]) for s in ref["set_events"]]
    assert got[-1]["sets"] == ref["sets"] and got[-1]["model_version"] == "final_a2:4bd0704b:6aa30435"


def test_contract_ws_jpeg_frame_and_errors(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "nonsense"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "frame", "t": 0.0, "present": True, "world": [[0, 0, 0]], "vis": [1] * 33})
        assert ws.receive_json()["type"] == "error"
        ws.send_bytes(struct.pack("<d", 0.25) + JPEG)
        m = ws.receive_json()
        assert m["type"] == "frame" and m["t"] == 0.25 and m["present"] is True
        assert len(m["world"]) == 33 and len(m["img"]) == 33 and len(m["vis"]) == 33
        m = ws.receive_json()                     # first prediction: not enough data yet
        assert m["type"] == "recognition" and m["status"] == "warming"


def test_api_recognize_skeleton_json(client, curl_frames):
    r = client.post("/api/recognize?events=false", json={"frames": curl_frames, "fps": 29.97})
    assert r.status_code == 200, r.text
    out = r.json()
    assert "events" not in out and out["status"] == "ok"
    assert out["clip_option_d"]["label"] == "barbell_biceps_curl"
    assert out["model_version"] == "final_a2:4bd0704b:6aa30435"


def test_api_recognize_video_multipart_equals_raw_body(client):
    data = VIDEO.read_bytes()
    r1 = client.post("/api/recognize?clip_option_d=false",
                     files={"video": (VIDEO.name, data, "video/mp4")})
    r2 = client.post("/api/recognize?clip_option_d=false", content=data,
                     headers={"Content-Type": "video/mp4"})
    assert r1.status_code == r2.status_code == 200, (r1.text, r2.text)
    a, b = r1.json(), r2.json()
    assert a["input"] == b["input"] and a["input"]["kind"] == "video" and a["input"]["frames"] > 0
    assert [e["status"] for e in a["events"]] == [e["status"] for e in b["events"]]
    assert a["clip_option_d"] is None


@pytest.mark.parametrize("kwargs, code", [
    ({"content": b"not a video", "headers": {"Content-Type": "video/mp4"}}, 422),
    ({"content": b"{", "headers": {"Content-Type": "application/json"}}, 400),
    ({"json": {"no_frames": 1}}, 400),
    ({"json": {"frames": [{"t": 0.0, "present": True, "world": None, "vis": None}]}}, 400),
    ({"content": b"x", "headers": {"Content-Type": "text/plain"}}, 400),
    ({"files": {"other": ("a.mp4", b"x", "video/mp4")}}, 400),
])
def test_api_recognize_errors(client, kwargs, code):
    r = client.post("/api/recognize", **kwargs)
    assert r.status_code == code, r.text
    assert "detail" in r.json()
