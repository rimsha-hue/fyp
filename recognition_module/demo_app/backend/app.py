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
  GET  /healthz                              liveness + model version (no token needed)
  GET  /api/curl_report/{name}               saved HTML form set report (COACH_FORM=1, token required in production)
  GET  /api/run_log/{name}                   run log download (demo, token required in production)

Deployment (COACH_ENV=production, tokens, stream limit): backend/deploy_guard.py and deploy/README.md.

WebSocket /ws/demo protocol (index.html coaching demo and the /test page)
  client -> server, text JSON:
    {"type": "start", "mode": "auto"|"target", "target": cls|null,
     "source": "webcam"|"upload", "threshold": 0.7,
     "set_id": n, "log": true?}                          begin countdown; log: write a run log at stop
    {"type": "go"}                                       countdown finished, set is live
    {"type": "threshold", "value": 0.7}
    {"type": "stop"}                                     -> {"type": "summary", ...}
    {"type": "idle"}                                     back to start screen
  client -> server, binary: little-endian float64 timestamp (s) + uint32 set_id + JPEG
    (set_id = the one sent with the latest "start"; frames of older sets are dropped)
  server -> client: {"type": "frame", ...} per processed frame (pose, angle, reps),
    {"type": "pred", ...} when a prediction was made, {"type": "summary"},
    {"type": "set_open", ...} once per set, when its label is stable and reps start to count,
    {"type": "error"} (bad control message, or a frame that failed: then with "t").
Frames are decoded in memory; no image from the camera or an upload is written to disk. With "log": true (the main
page) each finished set leaves a run log without images or landmarks in workdir/run_logs/ (run_log.py).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import struct
import tempfile
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from demo_app.backend import DEMO, REPO
from demo_app.backend.live_reps_r3b import LiveRepsR3b, flag_on, gate_on
from demo_app.backend import run_log, curl_report
from demo_app.backend.deploy_guard import DeployGuard
from demo_app.backend.rep_trace import TracedLiveReps
from demo_app.backend.pose import PosePool, check_against_training
from demo_app.backend.recognizer import Recognizer
from demo_app.backend.session import Session
from demo_app.backend.settings import demo_config, reps_config
from demo_app.backend.form_hooks import cycles_flag_on, form_flag_on
from src.form_rules.engine import _load_rules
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
    STATE["rec_r3b"] = Recognizer(mode="final_b1") if flag_on() else None    # /test page only
    STATE["refs"] = refs
    STATE["ref_skel"] = {}
    # warm-up (first MediaPipe / CUDA call is slow)
    STATE["pose"].detect_bgr(np.zeros((480, 640, 3), np.uint8))
    rec = STATE["rec"]
    import torch
    rec.logits(torch.zeros(1, 3, 4, rec.win, rec.graph.num_node, 1))
    print(f"[coach-vision] model {[str(p) for p in rec.ckpts]} ({rec.describe()['rule']}) on {rec.device}; pose {STATE['pose_check']['model']} "
          f"x{STATE['pose'].size} workers; classes {rec.classes}", flush=True)
    if STATE["rec_r3b"] is not None:
        b1 = STATE["rec_r3b"]
        b1.logits(torch.zeros(1, 3, 4, b1.win, b1.graph.num_node, 1))
        print(f"[coach-vision] COACH_REPS_R3B on: /test uses {b1.model_version} + rep counter A/R3b", flush=True)
        print(f"[coach-vision] COACH_REPS_GATE {'on: 5 s idle end (demo-only exception)' if gate_on() else 'off'}", flush=True)
    print(f"[coach-vision] COACH_FORM {'on: rule-based rep feedback' if form_flag_on() else 'off'}", flush=True)
    yield
    STATE["pose_exec"].shutdown(wait=False)


app = FastAPI(title="Coach Vision demo", lifespan=lifespan)
NO_STORE = {"Cache-Control": "no-store"}


class FreshStatic(StaticFiles):
    """Page files that the browser may not keep: an old app.js with a new server ignores the form messages."""

    def file_response(self, *a, **kw):
        r = super().file_response(*a, **kw)
        r.headers.update(NO_STORE)
        return r


def page(name: str) -> HTMLResponse:
    """A demo page whose script and style links carry the files' times, so copies cached earlier are not used either."""
    html = (DEMO / "static" / name).read_text(encoding="utf-8")
    stamp = max(int(p.stat().st_mtime) for p in (DEMO / "static").iterdir())
    return HTMLResponse(re.sub(r'(/static/[\w.]+\.(?:js|css))"', rf'\1?v={stamp}"', html), headers=NO_STORE)


app.mount("/static", FreshStatic(directory=DEMO / "static"), name="static")
app.add_middleware(DeployGuard)          # env-driven; no env set = unchanged local behaviour


@app.get("/healthz")
def healthz():
    rec: Recognizer = STATE["rec"]
    return {"status": "ok", "model_version": rec.model_version, "device": str(rec.device),
            "pose_workers": STATE["pose"].size, "live_streams": DeployGuard.active_streams}


@app.get("/")
def index():
    return page("index.html")


@app.get("/test")
def test_page():
    """Recognition-only test page (no reps, no reference clip)."""
    return page("test.html")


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
        # COACH_REPS_R3B flag: the model the /test page uses with the new rep counter (null = off)
        "reps_r3b": None if STATE["rec_r3b"] is None else STATE["rec_r3b"].describe(),
        "reps_gate": STATE["rec_r3b"] is not None and gate_on(),     # COACH_REPS_GATE: 5 s movement gate, demo only
        "form_rules": form_flag_on(),
        "reps_cycles": cycles_flag_on(),                             # COACH_REPS_CYCLES: full-cycle counter (default on)
        "form_cues": {k: v["cue"] for checks in _load_rules()["exercise"].values() for k, v in checks.items()},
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


@app.get("/api/curl_report/{name}")
def get_curl_report(name: str):
    path = curl_report.find(name)
    if path is None:
        raise HTTPException(404, "no such report")
    return FileResponse(path, media_type="text/html")


@app.get("/api/run_log/{name}")
def get_run_log(name: str):
    path = run_log.find(name)
    if path is None:
        raise HTTPException(404, "no such run log")
    return FileResponse(path, media_type="application/json", filename=name)


def _max_in_flight() -> int:
    """Frames a client may have waiting for their reply (stream.max_in_flight; env COACH_MAX_IN_FLIGHT overrides).
    A far-away server needs more: frames/s = in_flight / (network round trip + processing time)."""
    return int(os.environ.get("COACH_MAX_IN_FLIGHT") or demo_config()["stream"]["max_in_flight"])


async def finish_tasks(tasks: set, timeout: float = 3.0) -> None:
    """Let running work end, but never keep the end of a set waiting for a long queue."""
    left = [t for t in tasks if not t.done()]
    if left:
        _, late = await asyncio.wait(left, timeout=timeout)
        for t in late:
            t.cancel()


FRAME_HEADER = struct.Struct("<dI")      # float64 timestamp (s) + uint32 set_id


@app.websocket("/ws/demo")
async def ws_demo(ws: WebSocket):
    """The demo pages' protocol (module docstring). Unchanged, only moved from /ws.
    With the COACH_REPS_R3B flag on and ?reps=r3b (the /test page): final_b1 models, extra
    {"type": "reps_new"} messages and a "reps_new" field in the summary (live_reps_r3b.py), and
    {"type": "trace"} -> the last stopped run's debug export (rep_trace.py). With COACH_REPS_GATE also
    {"type": "idle_end"}, once, when no rep has moved 20 degrees for 5 s (live_reps_r3b.py)."""
    await ws.accept()
    r3b = STATE["rec_r3b"] is not None and ws.query_params.get("reps") == "r3b"
    rec: Recognizer = STATE["rec_r3b"] if r3b else STATE["rec"]
    # R3b needs 0.4-0.8 s of model time per second of video. Next to the recognition that can be more than one worker has, and
    # Stop then waits for the queue. With the full-cycle counter on it only runs for the /test page's trace or the 5 s gate.
    app_reps = r3b                                   # this client expects "reps_new" messages
    r3b = r3b and (not cycles_flag_on() or gate_on() or ws.query_params.get("trace") == "1")
    reps_sent: dict | None = None
    new_reps: TracedLiveReps | None = None           # r3b: one per set, from "go" to "stop"
    save_log = False                                 # the main page asks for a run log, /test does not
    last_run: tuple | None = None                    # (counter, summary) of the last stopped run, for "trace"
    new_tasks: set = set()
    pose: PosePool = STATE["pose"]
    sess = Session(rec)
    sess.tracker_opens = r3b
    loop = asyncio.get_running_loop()
    # one worker per session: predictions of a session run one at a time, off the
    # event loop, in submission order (so votes are applied in time order)
    pred_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="predict")
    send_lock = asyncio.Lock()
    # the browser keeps at most max_in_flight frames outstanding; +1 slack because
    # it may send the next frame just before this side's counter is decremented
    max_inflight = _max_in_flight() + 1
    inflight = 0
    tasks: set = set()

    async def send(obj):
        async with send_lock:
            await ws.send_text(json.dumps(obj))

    async def push_new(nr: LiveRepsR3b, set_id: int):
        """Send the new counter's state when it changed, whatever changed it."""
        now = sess.shown_reps(nr.state())
        if now != nr.sent:
            nr.sent = now
            await send({"type": "reps_new", "set_id": set_id, **now})
        if nr is new_reps:
            cm = sess.curl_message([(r.t_start, r.t_peak, r.t_end) for r in nr.reps()], None)
            if cm is not None:
                await send(cm)
        if nr is new_reps and nr.set_events and sess.detection.open(nr.set_events[0].t, nr.set_events[0].label):
            opened = sess.open_message()                 # names the exercise of the set, so its reps are known only now
            await send(opened if sess.cycles_on else {**opened, "reps": now["count"]})
            cm = sess.curl_message() if sess.cycles_on else None
            if cm is not None:
                await send(cm)
        if nr is new_reps and nr.idle_end():
            await send({"type": "idle_end", "set_id": set_id})          # the main page ends the set

    async def push_count(set_id: int):
        """The full-cycle count as a "reps_new" message, for clients of ?reps=r3b, when it changed."""
        nonlocal reps_sent
        if not app_reps or new_reps is not None or not sess.cycles_on or sess.phase != "live":
            return
        now = {"set_id": set_id, **sess.reps_state()}
        if now != reps_sent:
            reps_sent = now
            await send({"type": "reps_new", **now})

    async def count_new(nr: LiveRepsR3b, jobs: list, set_id: int):
        """Feature windows of one frame -> new counter (does not hold back the next frames)."""
        try:
            for job in jobs:
                nr.add_features(*await loop.run_in_executor(pred_exec, nr.compute, job))
                await push_new(nr, set_id)
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.exception("new rep counter failed, set=%s", set_id)
            try:
                await send({"type": "error", "set_id": set_id,
                            "message": f"New rep counter failed ({type(e).__name__})"})
            except Exception:
                pass

    async def handle_frame(t: float, set_id: int, jpeg: bytes):
        nonlocal inflight
        t0 = time.perf_counter()
        try:
            if not sess.is_current(set_id):          # frame of an older set: drop
                if set_id > sess.set_id:             # of a set whose "start" never arrived: without it nothing would ever come back
                    await send({"type": "need_start", "set_id": set_id})
                return
            res = await loop.run_in_executor(STATE["pose_exec"], pose.detect_jpeg, jpeg)
            msg = sess.on_pose(t, res, set_id)       # None if a new set started meanwhile
            if msg is None:
                return
            msg["server_ms"] = round(1000 * (time.perf_counter() - t0), 1)
            nr = new_reps
            feat_jobs = [] if nr is None else nr.add_frame(t, res.present, res.world, res.vis)
            if nr is not None:
                nr.note_frame(msg)
            await send(msg)
            if nr is not None and msg["rep_event"] and sess.cycles_on:      # do not wait for R3b's next analysis
                await push_new(nr, set_id)
            await push_count(set_id)
            job = sess.begin_predict(t)              # snapshot on the event loop
            if nr is not None and job is not None:
                nr.expect_prediction(t)
            if feat_jobs:
                task = asyncio.create_task(count_new(nr, feat_jobs, set_id))
                new_tasks.add(task)
                task.add_done_callback(new_tasks.discard)
            if sess.check_open(t):                   # stable already in the countdown
                await send(sess.open_message())
            if job is not None:
                out = None if job["snap"] is None else await loop.run_in_executor(
                    pred_exec, sess.compute, job)
                st = sess.end_predict(job, out)      # votes on the event loop
                if nr is not None:
                    nr.add_prediction(t, out, st)
                if st is not None:
                    await send({"type": "pred", "set_id": job["set_id"], "t": t, "pred": st})
                    if sess.check_open(t):
                        await send(sess.open_message())
                        cm = sess.curl_message() if sess.cycles_on else None    # reps done before the exercise was known
                        if cm is not None:
                            await send(cm)
                    await push_count(set_id)
                if nr is not None:                   # a set that just opened replays its earlier reps: show them now
                    await push_new(nr, set_id)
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
                    new_reps, save_log = None, c.get("log") is True
                elif kind == "go":
                    sess.go()
                    if r3b:                          # the counter's clip = the live set, without the countdown
                        new_reps = TracedLiveReps(rec)
                elif kind == "threshold":
                    sess.set_threshold(c.get("value"))
                elif kind == "stop":
                    await finish_tasks(tasks)
                    summ = sess.summary()
                    if new_reps is not None:
                        await finish_tasks(new_tasks)
                        summ["reps_new"] = sess.shown_reps(new_reps.finish())
                        if new_reps.set_events:          # a short set may open only now
                            e = new_reps.set_events[0]
                            sess.detection.open(e.t, e.label)
                            summ["detection"] = sess.detection.report()
                        summ["curl"] = sess.curl_message([(r.t_start, r.t_peak, r.t_end) for r in new_reps.reps()],
                                                         summ["reps_new"]["count"], force=True)
                        last_run = (new_reps, summ)
                    elif app_reps and sess.cycles_on:
                        summ["reps_new"] = sess.reps_state(final=True)
                    if save_log:
                        try:
                            doc = run_log.build(sess, summ, new_reps)
                            summ["log"] = await loop.run_in_executor(None, run_log.save, doc)
                        except Exception:            # the summary matters more than its log
                            logger.exception("run log not saved, set=%s", sess.set_id)
                            summ["log"] = None
                    if summ.get("curl"):
                        try:
                            summ["curl"]["html"] = await loop.run_in_executor(None, curl_report.save, summ)
                        except Exception:
                            logger.exception("curl report not saved, set=%s", sess.set_id)
                    new_reps, save_log = None, False
                    await send(summ)
                elif kind == "trace":                # debug export of the last stopped run
                    if last_run is None:
                        raise ValueError("no finished run to export")
                    await send({"type": "trace", "trace": last_run[0].trace(last_run[1])})
                elif kind == "idle":
                    sess.phase = "idle"
            except (ValueError, TypeError, KeyError) as e:   # bad message: report, keep socket
                await send({"type": "error", "message": str(e)})
                if kind == "stop":                           # the page is waiting for the end of the set
                    logger.exception("summary failed, set=%s", sess.set_id)
                    await send({"type": "summary_failed", "set_id": sess.set_id})
    except WebSocketDisconnect:
        pass
    finally:
        for t in [*tasks, *new_tasks]:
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
    max_inflight = _max_in_flight() + 1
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
            stream.add_frame(t, res.present, res.world, res.vis, res.img,
                             res.width / res.height if res.height else None)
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
                    live.add_frame(f.t, f.present, f.world, f.vis, f.img)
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
