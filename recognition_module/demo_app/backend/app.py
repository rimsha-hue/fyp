"""Coach Vision live demo server (FastAPI + WebSocket).

Run from the repo root (binds to 127.0.0.1 only):
  .venv\\Scripts\\python.exe -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port 8000

Routes
  GET  /, /test, /api/config, /ref/...       demo pages and their data
  POST /api/recognize                        video or skeleton frames -> sets + events
                                             (docs/RECOGNITION_API.md section 7)
  WS   /ws                                   live stream in the RECOGNITION_API contract
                                             (RecognitionEvent / SetEvent; section 7)
  WS   /ws/demo                              the demo pages' own protocol (below)

WebSocket /ws/demo protocol (index.html coaching demo and the /test page)
  client -> server, text JSON:
    {"type": "start", "mode": "auto"|"target", "target": cls|null,
     "source": "webcam"|"upload", "threshold": 0.7,
     "set_id": n}                                        begin countdown
    {"type": "go"}                                       countdown finished, set is live
    {"type": "threshold", "value": 0.7}
    {"type": "stop"}                                     -> {"type": "summary", ...}
    {"type": "idle"}                                     back to start screen
  client -> server, binary: little-endian float64 timestamp (s) + uint32 set_id + JPEG
    (set_id = the one sent with the latest "start"; frames of older sets are dropped)
  server -> client: {"type": "frame", ...} per processed frame (pose, angle, reps),
    {"type": "pred", ...} when a prediction was made, {"type": "summary"},
    {"type": "error"} (bad control message, or a frame that failed: then with "t").
Frames are decoded in memory; nothing from the camera or an upload is written to disk.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
import tempfile
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from demo_app.backend import DEMO, REPO
from demo_app.backend.pose import PosePool, check_against_training
from demo_app.backend.recognizer import Recognizer
from demo_app.backend.session import Session
from demo_app.backend.settings import demo_config, reps_config
from src.inference.recognize import (FINAL, LiveRecognition, VideoReadError, load_recognizer,
                                     recognize_skeleton, recognize_video)
from src.live.contracts import FrameSample
from src.research.quality import load_candidates

STATE: dict = {}
logger = logging.getLogger("coach_vision")


def _load_refs() -> dict:
    doc = json.loads((DEMO / "config/reference_clips.json").read_text(encoding="utf-8"))
    return doc["clips"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = demo_config()
    refs = _load_refs()
    first = next(iter(refs.values()))
    STATE["pose_check"] = check_against_training(REPO / cfg["data"]["skeletons_root"],
                                                 first["name"])
    STATE["pose"] = PosePool()
    STATE["pose_exec"] = ThreadPoolExecutor(max_workers=STATE["pose"].size,
                                            thread_name_prefix="pose")
    STATE["rec"] = Recognizer()
    STATE["refs"] = refs
    STATE["ref_skel"] = {}
    # warm-up (first MediaPipe / CUDA call is slow)
    STATE["pose"].detect_bgr(np.zeros((480, 640, 3), np.uint8))
    rec = STATE["rec"]
    import torch
    rec.logits(torch.zeros(1, 3, 4, rec.win, rec.graph.num_node, 1))
    print(f"[coach-vision] model {[str(p) for p in rec.ckpts]} ({rec.describe()['rule']}) on {rec.device}; pose {STATE['pose_check']['model']} "
          f"x{STATE['pose'].size} workers; classes {rec.classes}", flush=True)
    yield
    STATE["pose_exec"].shutdown(wait=False)


app = FastAPI(title="Coach Vision demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=DEMO / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(DEMO / "static/index.html")


@app.get("/test")
def test_page():
    """Recognition-only test page (no reps, no reference clip)."""
    return FileResponse(DEMO / "static/test.html")


@app.get("/api/config")
def api_config():
    rec: Recognizer = STATE["rec"]
    cfg = demo_config()
    rc = reps_config()
    return JSONResponse({
        "classes": rec.classes,
        "ui": cfg["ui"],
        "stream": cfg["stream"],
        "model": rec.describe(),
        "pose": STATE["pose_check"],
        "reps": {c: {"signal": v["signal"], "arc_joint": v.get("arc_joint")}
                 for c, v in rc["classes"].items()},
        "references": {c: {"name": v["name"], "fps": v["effective_fps"]}
                       for c, v in STATE["refs"].items()},
    })


def _ref(cls: str) -> dict:
    r = STATE["refs"].get(cls)
    if r is None:                                   # only the listed clips are served
        raise HTTPException(404, "no reference clip for this class")
    return r


@app.get("/ref/{cls}/video")
def ref_video(cls: str):
    r = _ref(cls)
    root = (REPO / demo_config()["data"]["videos_root"]).resolve()
    path = (REPO / r["video"]).resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(404, "reference video missing")
    # all reference clips are h264; serve as mp4 so browsers play .MOV containers too
    return FileResponse(path, media_type="video/mp4")


@app.get("/ref/{cls}/skeleton")
def ref_skeleton(cls: str):
    r = _ref(cls)
    if cls not in STATE["ref_skel"]:
        cands = load_candidates(REPO / r["skeleton_dir"])
        frames = [None if not c else {"img": np.round(c[0]["img"], 4).tolist(),
                                      "vis": np.round(c[0]["vis"], 3).tolist()}
                  for c in cands]                    # pose[0], as in training
        STATE["ref_skel"][cls] = {"fps": r["effective_fps"], "frames": frames}
    return JSONResponse(STATE["ref_skel"][cls])


FRAME_HEADER = struct.Struct("<dI")      # float64 timestamp (s) + uint32 set_id


@app.websocket("/ws/demo")
async def ws_demo(ws: WebSocket):
    """The demo pages' protocol (module docstring). Unchanged, only moved from /ws."""
    await ws.accept()
    rec: Recognizer = STATE["rec"]
    pose: PosePool = STATE["pose"]
    sess = Session(rec)
    loop = asyncio.get_running_loop()
    # one worker per session: predictions of a session run one at a time, off the
    # event loop, in submission order (so votes are applied in time order)
    pred_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="predict")
    send_lock = asyncio.Lock()
    # the browser keeps at most max_in_flight frames outstanding; +1 slack because
    # it may send the next frame just before this side's counter is decremented
    max_inflight = int(demo_config()["stream"]["max_in_flight"]) + 1
    inflight = 0
    tasks: set = set()

    async def send(obj):
        async with send_lock:
            await ws.send_text(json.dumps(obj))

    async def handle_frame(t: float, set_id: int, jpeg: bytes):
        nonlocal inflight
        t0 = time.perf_counter()
        try:
            if not sess.is_current(set_id):          # frame of an older set: drop
                return
            res = await loop.run_in_executor(STATE["pose_exec"], pose.detect_jpeg, jpeg)
            msg = sess.on_pose(t, res, set_id)       # None if a new set started meanwhile
            if msg is None:
                return
            msg["server_ms"] = round(1000 * (time.perf_counter() - t0), 1)
            await send(msg)
            job = sess.begin_predict(t)              # snapshot on the event loop
            if job is not None:
                out = None if job["snap"] is None else await loop.run_in_executor(
                    pred_exec, sess.stream.compute, job["snap"])
                st = sess.end_predict(job, out)      # votes on the event loop
                if st is not None:
                    await send({"type": "pred", "set_id": job["set_id"], "t": t, "pred": st})
        except WebSocketDisconnect:
            pass
        except Exception as e:                       # never lose an error in this task
            logger.exception("frame t=%.3f set=%s failed", t, set_id)
            try:
                await send({"type": "error", "t": t, "set_id": set_id,
                            "message": f"Frame processing failed ({type(e).__name__})"})
            except Exception:
                pass                                 # socket already closed
        finally:
            inflight -= 1

    try:
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                b = m["bytes"]
                if len(b) <= FRAME_HEADER.size:
                    continue
                if inflight >= max_inflight:          # drop instead of queueing (latency)
                    continue
                inflight += 1
                t, set_id = FRAME_HEADER.unpack(b[:FRAME_HEADER.size])
                task = asyncio.create_task(handle_frame(t, set_id, b[FRAME_HEADER.size:]))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
                continue
            try:
                c = json.loads(m.get("text") or "{}")
            except json.JSONDecodeError:
                continue
            if not isinstance(c, dict):
                continue
            kind = c.get("type")
            try:
                if kind == "start":
                    sess.start(c.get("mode", "auto"), c.get("target"), c.get("source", "webcam"),
                               c.get("threshold"), int(c.get("set_id", 0)))
                elif kind == "go":
                    sess.go()
                elif kind == "threshold":
                    sess.set_threshold(c.get("value"))
                elif kind == "stop":
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await send(sess.summary())
                elif kind == "idle":
                    sess.phase = "idle"
            except (ValueError, TypeError, KeyError) as e:   # bad message: report, keep socket
                await send({"type": "error", "message": str(e)})
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks:
            t.cancel()
        pred_exec.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------ recognition API (contract)
def api_rec() -> Recognizer:
    """The recognizer behind /api/recognize and /ws: the server's own when demo.yaml model.mode is
    FINAL (final_b1, the default), else the final models loaded once (the contract is FINAL)."""
    rec: Recognizer = STATE["rec"]
    if rec.mode == FINAL:
        return rec
    if "rec_final" not in STATE:
        STATE["rec_final"] = load_recognizer(str(rec.device))
    return STATE["rec_final"]


def _flag(v: str | None, default: bool) -> bool:
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off")


def _multipart_file(ctype: str, body: bytes, field: str) -> bytes | None:
    """The file in form field `field` of a multipart/form-data body (stdlib email parser; the
    python-multipart package is not installed)."""
    msg = BytesParser(policy=email_policy).parsebytes(
        b"Content-Type: " + ctype.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    if not msg.is_multipart():
        return None
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == field:
            return part.get_payload(decode=True)
    return None


def _recognize_bytes(data: bytes, rec: Recognizer, events: bool, option_d: bool) -> dict:
    """OpenCV needs a file: the upload goes to a temporary file that is deleted when done."""
    fd, path = tempfile.mkstemp(suffix=".video")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return recognize_video(path, rec, pose=STATE["pose"], events=events, clip_option_d=option_d)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


@app.post("/api/recognize")
async def api_recognize(request: Request):
    """Video (multipart field 'video', or a raw video body) or JSON {"frames": [...]} ->
    docs/RECOGNITION_API.md section 6. Query: events=true|false, clip_option_d=true|false."""
    q = request.query_params
    events, option_d = _flag(q.get("events"), True), _flag(q.get("clip_option_d"), True)
    ctype = request.headers.get("content-type", "")
    body = await request.body()
    rec = api_rec()
    loop = asyncio.get_running_loop()
    try:
        if ctype.startswith("application/json"):
            try:
                doc = json.loads(body or b"null")
            except json.JSONDecodeError:
                raise ValueError("body is not valid JSON") from None
            if not isinstance(doc, dict) or "frames" not in doc:
                raise ValueError('JSON body must be {"frames": [...]}')
            out = await loop.run_in_executor(None, lambda: recognize_skeleton(
                doc, rec, events=events, clip_option_d=option_d))
        else:
            if ctype.startswith("multipart/form-data"):
                data = _multipart_file(ctype, body, "video")
                if data is None:
                    raise ValueError("multipart body has no 'video' file field")
            elif ctype.startswith(("video/", "application/octet-stream")):
                data = body
            else:
                raise ValueError('send a video (multipart field "video") or JSON {"frames": [...]}')
            if not data:
                raise ValueError("empty video")
            out = await loop.run_in_executor(None, _recognize_bytes, data, rec, events, option_d)
    except VideoReadError as e:
        raise HTTPException(422, str(e)) from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return JSONResponse(out)


LIVE_HEADER = struct.Struct("<d")        # float64 capture time (s), then the JPEG bytes


@app.websocket("/ws")
async def ws_contract(ws: WebSocket):
    """Live stream in the RECOGNITION_API contract (docs/RECOGNITION_API.md section 7).

    client -> server
      binary   float64 little-endian capture time t (s) + JPEG   (the server runs MediaPipe)
      text     {"type": "frame", "t", "present", "world", "vis"}  (landmarks computed elsewhere)
               {"type": "end"}     close an open set, reply with {"type": "summary"}; state reset
               {"type": "reset"}   drop all state, no reply
    server -> client
      FrameSample dict per JPEG frame (type "frame"; world, img, vis), unless ?frames=false
      RecognitionEvent dict (type "recognition", + top3, set) every predict_every_s
      SetEvent dict (type "set") when a set opens or closes
      {"type": "summary", "sets": [...], "model_version", "frames", "frames_with_body"} after "end"
      {"type": "error", "message", "t"?}
    """
    await ws.accept()
    rec = api_rec()
    pose: PosePool = STATE["pose"]
    live = LiveRecognition(rec)
    echo = _flag(ws.query_params.get("frames"), True)
    loop = asyncio.get_running_loop()
    pred_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="predict")
    send_lock = asyncio.Lock()
    max_inflight = int(demo_config()["stream"]["max_in_flight"]) + 1
    inflight = 0
    tasks: set = set()

    async def send(obj):
        async with send_lock:
            await ws.send_text(json.dumps(obj))

    async def predict(t: float, stream: LiveRecognition):
        job = stream.begin(t)                         # snapshot on the event loop
        if job is None:
            return
        res = await loop.run_in_executor(pred_exec, stream.compute, job)
        if stream is not live:                        # reset meanwhile: drop
            return
        for m in stream.finish(job, res):             # votes + sets on the event loop
            await send(m)

    async def handle_jpeg(t: float, jpeg: bytes, stream: LiveRecognition):
        nonlocal inflight
        try:
            res = await loop.run_in_executor(STATE["pose_exec"], pose.detect_jpeg, jpeg)
            if stream is not live:
                return
            stream.add_frame(t, res.present, res.world, res.vis)
            if echo:
                await send(FrameSample(t=t, present=res.present, world=res.world, img=res.img,
                                       vis=res.vis).to_json())
            await predict(t, stream)
        except WebSocketDisconnect:
            pass
        except Exception as e:                        # never lose an error in this task
            logger.exception("contract frame t=%.3f failed", t)
            try:
                await send({"type": "error", "t": t,
                            "message": f"Frame processing failed ({type(e).__name__})"})
            except Exception:
                pass
        finally:
            inflight -= 1

    try:
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                b = m["bytes"]
                if len(b) <= LIVE_HEADER.size or inflight >= max_inflight:
                    continue                          # empty, or drop instead of queueing (latency)
                inflight += 1
                (t,) = LIVE_HEADER.unpack(b[:LIVE_HEADER.size])
                task = asyncio.create_task(handle_jpeg(float(t), b[LIVE_HEADER.size:], live))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
                continue
            try:
                c = json.loads(m.get("text") or "{}")
                if not isinstance(c, dict):
                    raise ValueError("message must be a JSON object")
                kind = c.get("type")
                if kind == "frame":
                    f = FrameSample.from_json(c)
                    live.add_frame(f.t, f.present, f.world, f.vis)
                    await predict(f.t, live)
                elif kind == "end":
                    await asyncio.gather(*tasks, return_exceptions=True)
                    for s in live.end():
                        await send(s)
                    await send({"type": "summary", "model_version": rec.model_version,
                                "sets": live.tracker.closed, "frames": live.n_frames,
                                "frames_with_body": live.n_body})
                    live = LiveRecognition(rec)
                elif kind == "reset":
                    live = LiveRecognition(rec)
                else:
                    raise ValueError(f"unknown message type {kind!r}")
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as e:
                await send({"type": "error", "message": str(e)})
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks:
            t.cancel()
        pred_exec.shutdown(wait=False, cancel_futures=True)
