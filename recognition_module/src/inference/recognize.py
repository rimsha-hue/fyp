"""Exercise recognition inference API: video or skeleton frames in, RecognitionEvents + sets out.

Contract: docs/RECOGNITION_API.md. Message classes: src/live/contracts.py (imported, not changed).

Nothing here re-implements recognition. The live path is demo_app's StreamRecognizer
(snapshot -> compute -> apply: 30 fps grid, preprocess_clip, last window, option (d), vote),
pose estimation is demo_app's PosePool (training MediaPipe settings), the model is demo_app's
Recognizer in mode FINAL ("final_b1"). All rules and thresholds are read from demo_app/config/demo.yaml.
New here: SetTracker (the simple set rule of the spec), the mapping of the stream state to
RecognitionEvent, and clip_option_d (stride-1 windows of the whole clip, Stage 9 rule).

    from src.inference.recognize import load_recognizer, recognize_video, recognize_skeleton
    rec = load_recognizer("cpu")
    out = recognize_video("clip.mp4", rec)
    out = recognize_skeleton(frames, rec)          # frames = list of {t, present, world, vis}

Live use (the /ws endpoint): one LiveRecognition per connection,
    live.add_frame(t, present, world, vis)
    job = live.begin(t)                 # None unless a prediction is due
    res = live.compute(job)             # heavy part, may run in a worker thread
    msgs = live.finish(job, res)        # [RecognitionEvent dict, SetEvent dicts...]
    msgs = live.end()                   # close an open set at the end of the stream
"""
from __future__ import annotations

import json
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from demo_app.backend import DEMO, REPO
from demo_app.backend.recognizer import Recognizer, StreamRecognizer, softmax
from demo_app.backend.settings import demo_config
from src.form_rules.measures import measure
from src.inference import motion_check
from src.live.contracts import RecognitionEvent, SetEvent, jsonable
from src.research.dataset_v2 import WindowDataset

ACTIVE = ("ok", "uncertain")            # the model ran
IDLE = ("not_moving", "no_body")
SET_LOOKBACK_S = 6.0                    # a set starts at most this long before it is opened
SET_IDLE_CLOSE_S = 5.0                  # idle this long closes a set
FINAL = "final_b1"                      # the model of the API contract (recognition-v1.1; v1.0 used final_a2)

SPLIT = REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json"
FIT3D_TEST = re.compile(r"[\\/]s(08|09|10|11)[\\/_]", re.I)


class VideoReadError(RuntimeError):
    """The video could not be opened or decoded (HTTP 422)."""


# ------------------------------------------------------------------------------------------- loading
def load_recognizer(device: str = "cpu") -> Recognizer:
    """The frozen final B1 models with option (d). Recognizer itself refuses to load if a checkpoint's
    SHA-256 is not in results/final_b1/README.md or a rebuilt data config differs; this also checks
    that it really is the 2-seed + mirror setup."""
    rec = Recognizer(mode=FINAL, device=device)
    if len(rec.nets) != 2 or not rec.mirror_tta or len(rec.sha256) != 2:
        raise RuntimeError(f"{FINAL} must be 2 seeds + mirror, got {rec.describe()['rule']}")
    readme = (REPO / f"results/{FINAL}/README.md").read_text(encoding="utf-8")
    if not all(h in readme for h in rec.sha256):
        raise RuntimeError(f"checkpoint SHA-256 not in results/{FINAL}/README.md")
    return rec


_POSE: dict = {}


def default_pose_pool(workers: int | None = None):
    """A PosePool with the demo (= training) MediaPipe settings, checked once against the 'extraction'
    block of the training skeleton files, as the demo server does at start-up."""
    from demo_app.backend.pose import PosePool, check_against_training
    key = workers or 0
    if key not in _POSE:
        if "check" not in _POSE:
            refs = json.loads((DEMO / "config/reference_clips.json").read_text(encoding="utf-8"))["clips"]
            _POSE["check"] = check_against_training(REPO / demo_config()["data"]["skeletons_root"],
                                                    next(iter(refs.values()))["name"])
        _POSE[key] = PosePool(workers)
    return _POSE[key]


def check_allowed(path) -> None:
    """Research guard for the CLI: refuse Stage 9 test clips (the test set is spent) and Fit3D s08-s11
    (rep test set). Matches the clip name alone (file stem or folder name, case-insensitive) against
    the test clips' names, because the raw video folders are not named like the classes
    (e.g. 'tricep Pushdown/tricep pushdown_42.mp4')."""
    p = Path(path)
    if FIT3D_TEST.search(str(p.resolve())):
        raise PermissionError(f"Fit3D s08-s11 are the rep test set; refusing {path}")
    test = {n.split("/")[-1].lower() for n in json.loads(SPLIT.read_text(encoding="utf-8"))["test"]}
    leaf = (p.name if p.is_dir() else p.stem).lower()
    if leaf in test:
        raise PermissionError(f"{p.name} is a Stage 9 test clip; refusing")


# --------------------------------------------------------------------------------------- set tracker
class SetTracker:
    """The simple set rule of docs/RECOGNITION_API.md section 5 (pure Python, no model).

    Same interface as the rep work's tracker (src/live/set_tracker.py), so it can be swapped:
        events = tr.update(recognition_event)   # -> [SetEvent]
        events = tr.finish(t_last)              # close an open set at the end of the stream
    Summaries: tr.current() (the set of the last update, t_end None while open), tr.closed (list).
    """

    def __init__(self, classes: list, lookback_s: float = SET_LOOKBACK_S,
                 idle_close_s: float = SET_IDLE_CLOSE_S):
        self.classes = list(classes)
        self.lookback_s = float(lookback_s)
        self.idle_close_s = float(idle_close_s)
        self.hist: deque = deque()            # recent events: dict(t, t0, t1, status, raw, probs)
        self.set_id = 0
        self.cur: dict | None = None          # open set: id, label (opening), preds, last, t_start
        self.prev_t_end = -np.inf
        self.idle_since: float | None = None
        self.closed: list = []
        self._just_closed: dict | None = None

    # ----------------------------------------------------------------------------------- updates
    def update(self, ev: RecognitionEvent) -> list:
        e = {"t": float(ev.t), "t0": float(ev.window[0]), "t1": float(ev.window[1]), "status": ev.status,
             "raw": ev.raw_label, "probs": None if ev.probs is None else np.asarray(ev.probs, np.float64)}
        self.hist.append(e)
        while self.hist and self.hist[0]["t"] < e["t"] - self.lookback_s - 5.0:
            self.hist.popleft()
        self._just_closed = None
        out = []
        if e["status"] in ACTIVE:
            self.idle_since = None
            if self.cur is not None:
                self.cur["preds"].append(e)
                if e["raw"] == self.cur["label"]:
                    self.cur["last"] = len(self.cur["preds"]) - 1
        elif e["status"] in IDLE:
            if self.idle_since is None:
                self.idle_since = e["t"]
            if self.cur is not None and e["t"] - self.idle_since >= self.idle_close_s - 1e-9:
                out.append(self._close(e["t"], "idle"))
        if ev.stable and ev.status == "ok" and ev.voted_label is not None:
            if self.cur is not None and ev.voted_label != self.cur["label"]:
                out.append(self._close(e["t"], "label_change"))
            if self.cur is None:
                out.append(self._open(e, ev.voted_label))
        return out

    def finish(self, t: float | None) -> list:
        self._just_closed = None
        if self.cur is None:
            return []
        return [self._close(float(t) if t is not None else self.cur["preds"][-1]["t"], "end_of_input")]

    # ---------------------------------------------------------------------------------- internals
    def _open(self, e: dict, label: str) -> SetEvent:
        """Walk back over the unbroken run of active predictions ending now (not further than
        lookback_s, not before the previous set's end); the set starts at the window of the earliest
        one whose raw label is the set label."""
        lower = max(e["t"] - self.lookback_s, self.prev_t_end)
        run = []
        for h in reversed(self.hist):
            if h is not e and (h["status"] not in ACTIVE or h["t0"] < lower):
                break
            run.append(h)
        run.reverse()
        first = next((i for i, h in enumerate(run) if h["raw"] == label), len(run) - 1)
        preds = run[first:]
        last = max((i for i, h in enumerate(preds) if h["raw"] == label), default=len(preds) - 1)
        self.set_id += 1
        self.cur = {"set_id": self.set_id, "label": label, "preds": preds, "last": last,
                    "t_start": max(preds[0]["t0"], self.prev_t_end)}
        s = self._summary(self.cur, None)
        return SetEvent(kind="open", set_id=self.set_id, t=e["t"], label=s["label"],
                        label_conf=s["label_conf"], t_start=s["t_start"], reason="stable_label")

    def _close(self, t: float, reason: str) -> SetEvent:
        c = self.cur
        s = self._summary(c, c["preds"][c["last"]]["t1"])
        self.prev_t_end = s["t_end"]
        self.closed.append(s)
        self._just_closed = s
        self.cur = None
        return SetEvent(kind="close", set_id=c["set_id"], t=t, label=s["label"], label_conf=s["label_conf"],
                        t_start=s["t_start"], reason=reason)

    def _summary(self, c: dict, t_end: float | None) -> dict:
        ps = [h["probs"] for h in c["preds"][:c["last"] + 1] if h["probs"] is not None]
        if ps:
            P = np.mean(ps, axis=0)
            top = np.argsort(-P)[:3]
            label, conf = self.classes[int(top[0])], float(P[top[0]])
            top3 = [[self.classes[int(i)], round(float(P[i]), 4)] for i in top]
        else:
            label, conf, top3 = c["label"], 0.0, []
        return {"set_id": c["set_id"], "label": label, "label_conf": round(conf, 4), "top3": top3,
                "t_start": round(float(c["t_start"]), 4),
                "t_end": None if t_end is None else round(float(t_end), 4), "n_predictions": len(ps)}

    def current(self) -> dict | None:
        """Set of the last update: the open one (t_end None), else the one it just closed, else None."""
        if self.cur is not None:
            return self._summary(self.cur, None)
        return self._just_closed


# ---------------------------------------------------------------------------------- live recognition
class LiveRecognition:
    """One stream (a connection or a file): StreamRecognizer + SetTracker -> contract messages."""

    def __init__(self, rec: Recognizer):
        self.rec = rec
        self.sr = StreamRecognizer(rec)
        self.recent = motion_check.Recent()
        self.tracker = SetTracker(rec.classes)
        self.threshold = float(demo_config()["ui"]["threshold"])
        self.win_s = (rec.win - 1) / rec.target_fps
        self.last_t: float | None = None
        self.n_frames = 0
        self.n_body = 0
        self.events: list = []
        self.set_events: list = []

    def add_frame(self, t: float, present: bool, world=None, vis=None, img=None, aspect=None) -> None:
        """img (33 x 2, 0..1) and aspect (width / height) are optional: with them the motion check can tell a pull-up from an
        overhead press (src/inference/motion_check.py)."""
        t = float(t)
        if present:
            world = np.asarray(world, np.float32)
            vis = np.asarray(vis, np.float32)
            if world.shape != (33, 3) or vis.shape != (33,):
                raise ValueError(f"frame t={t}: world must be 33 x 3 and vis 33 values")
        self.sr.add(t, bool(present), world if present else None, vis if present else None)
        self.recent.add(measure(t, bool(present), world, vis, img, aspect))
        self.n_frames += 1
        self.n_body += bool(present)
        self.last_t = t if self.last_t is None else max(self.last_t, t)

    def begin(self, t: float) -> dict | None:
        """On the caller's (event-loop) thread: None unless a prediction is due at t."""
        if not self.sr.due(t):
            return None
        return {"t": float(t), "snap": self.sr.snapshot(t), "rows": self.recent.until(float(t))}

    def compute(self, job: dict):
        """Heavy part (grid, preprocessing, model); reads only the job's snapshot."""
        return None if job["snap"] is None else motion_check.apply(self.sr.compute(job["snap"]), self.rec.classes, job["rows"])

    def finish(self, job: dict, res) -> list:
        """Vote + set tracker on the caller's thread -> [RecognitionEvent dict, SetEvent dicts...]."""
        t = job["t"]
        win = (t - self.win_s, t)
        mv = self.rec.model_version
        top3 = []
        if res is None:
            ev = RecognitionEvent(t=t, window=win, status="warming", model_version=mv)
        else:
            st = self.sr.apply(res, self.threshold)
            if res["status"] == "ok":
                # StreamRecognizer has no "uncertain" status: ok + not_sure is reported as "uncertain"
                ev = RecognitionEvent(t=t, window=win, status="uncertain" if st["not_sure"] else "ok",
                                      raw_label=st["raw"], probs=res["p"], voted_label=st["label"],
                                      voted_conf=st["conf"], stable=bool(st["stable"]), model_version=mv)
                top3 = [[d["label"], d["p"]] for d in st["top3"]]
            else:
                ev = RecognitionEvent(t=t, window=win, status=res["status"], model_version=mv)
        sevs = self.tracker.update(ev)
        d = ev.to_json()
        d["top3"] = jsonable(top3)
        d["set"] = jsonable(self.tracker.current())
        sd = [s.to_json() for s in sevs]
        self.events.append(d)
        self.set_events += sd
        return [d] + sd

    def step(self, t: float) -> list:
        """begin + compute + finish in the calling thread (files, tests)."""
        job = self.begin(t)
        return [] if job is None else self.finish(job, self.compute(job))

    def end(self) -> list:
        sd = [s.to_json() for s in self.tracker.finish(self.last_t)]
        self.set_events += sd
        return sd

    def reset(self) -> None:
        self.__init__(self.rec)


# --------------------------------------------------------------------------------- offline option (d)
def clip_option_d(rec: Recognizer, world: np.ndarray, present: np.ndarray, fps: float,
                  batch: int = 256) -> dict | None:
    """Stage 9 option (d) on the whole clip: the clip built as in training (rec.clip_from_pose0 =
    build_clip for source=world, selection=pose0), EVERY window (stride 1, train=False), each window
    = mean over the 2 seeds of (plain + mirror) / 2 (rec.logits), then the mean over windows.
    Same value as eval_test_final.option_d on window_clip_logits(stride=1) (linear, so the order
    of the two means does not matter beyond float rounding). None if no window can be built."""
    if not np.any(present):
        return None
    clip = rec.clip_from_pose0(np.asarray(world, np.float32), np.asarray(present, bool), float(fps))
    ds = WindowDataset(clips={"clip": clip}, names=["clip"], labels={"clip": 0}, layout=rec.layout,
                       win=rec.win, stride=1, max_windows=None, train=False)
    if len(ds) == 0:
        return None
    L = rec.window_logits(ds, batch=batch).mean(0)
    p = softmax(L)
    return {"label": rec.classes[int(p.argmax())], "probs": jsonable(p), "logits": jsonable(L),
            "n_windows": len(ds), "_logits_full": L}


# ------------------------------------------------------------------------------------------ whole run
def _run(ts, present, world, vis, rec: Recognizer, fps: float, kind: str,
         events: bool = True, option_d: bool = True, img=None, aspect=None) -> dict:
    live = LiveRecognition(rec)
    for i, t in enumerate(ts):
        p = bool(present[i])
        live.add_frame(float(t), p, world[i] if p else None, vis[i] if p else None,
                       img[i] if p and img is not None else None, aspect)
        live.step(float(t))
    live.end()
    any_body = bool(np.any(present))
    d = clip_option_d(rec, world, present, fps) if (option_d and any_body) else None
    if d is not None:
        d.pop("_logits_full")
    out = {"model_version": rec.model_version, "classes": list(rec.classes),
           "status": "ok" if any_body else "no_body",
           "input": {"kind": kind, "frames": int(len(ts)), "frames_with_body": int(np.sum(present)),
                     "duration_s": round(float(ts[-1] - ts[0]), 4) if len(ts) else 0.0,
                     "fps": round(float(fps), 4)},
           "sets": live.tracker.closed, "set_events": live.set_events}
    if events:
        out["events"] = live.events
    out["clip_option_d"] = d
    return out


def frames_to_arrays(frames):
    """Section 2(b) frames -> (ts, present, world (T,33,3) NaN-filled, vis (T,33)). ValueError if bad."""
    if not isinstance(frames, list) or not frames:
        raise ValueError("frames must be a non-empty list")
    T = len(frames)
    ts = np.zeros(T)
    present = np.zeros(T, bool)
    world = np.full((T, 33, 3), np.nan, np.float32)
    vis = np.zeros((T, 33), np.float32)
    for i, f in enumerate(frames):
        if not isinstance(f, dict) or "t" not in f or "present" not in f:
            raise ValueError(f"frame {i}: needs 't' and 'present'")
        ts[i] = float(f["t"])
        if not np.isfinite(ts[i]):
            raise ValueError(f"frame {i}: t must be a finite number")
        present[i] = bool(f["present"])
        if present[i]:
            try:
                w = np.array(f.get("world"), np.float32)
                v = np.array(f.get("vis"), np.float32)
            except (TypeError, ValueError):
                raise ValueError(f"frame {i}: world / vis are not numbers") from None
            if w.shape != (33, 3) or v.shape != (33,):
                raise ValueError(f"frame {i}: present frames need world 33 x 3 and vis 33 values")
            world[i], vis[i] = w, v
    if np.any(np.diff(ts) < 0):
        raise ValueError("frame times t must not go backwards")
    return ts, present, world, vis


def estimate_fps(ts: np.ndarray) -> float:
    dt = np.diff(ts)
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else float(demo_config()["stream"].get("fps", 30.0))


def recognize_skeleton(frames, rec: Recognizer, fps: float | None = None, events: bool = True,
                       clip_option_d: bool = True) -> dict:
    """Skeleton frames (list, or {"frames": [...], "fps": optional}) -> spec section 6 dict.
    The live path is simulated on the frame times (a prediction every predict_every_s).
    fps (only for clip_option_d, which treats the frames as evenly spaced): argument, else the
    "fps" key, else 1 / median frame interval."""
    if isinstance(frames, dict):
        fps = fps or frames.get("fps")
        frames = frames.get("frames")
    ts, present, world, vis = frames_to_arrays(frames)
    fps = float(fps) if fps else estimate_fps(ts)
    return _run(ts, present, world, vis, rec, fps, "skeleton", events, clip_option_d)


def video_poses(path, pose=None, chunk: int = 64):
    """Every frame of a video through PosePool -> (fps, present, world, img, vis). Frames are decoded
    in chunks (never the whole video in memory) and not stored."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoReadError("cannot read video")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not fps > 0:
        cap.release()
        raise VideoReadError("cannot read video (no frame rate)")
    pose = pose or default_pose_pool()
    present, world, img, vis = [], [], [], []
    with ThreadPoolExecutor(pose.size) as ex:
        while True:
            batch = []
            while len(batch) < chunk:
                ok, bgr = cap.read()
                if not ok:
                    break
                batch.append(bgr)
            if not batch:
                break
            for r in ex.map(pose.detect_bgr, batch):
                present.append(r.present)
                world.append(r.world if r.present else np.full((33, 3), np.nan, np.float32))
                img.append(r.img if r.present else np.full((33, 2), np.nan, np.float32))
                vis.append(r.vis if r.present else np.zeros(33, np.float32))
    cap.release()
    if not present:
        raise VideoReadError("cannot read video (no frames)")
    return fps, np.array(present), np.stack(world), np.stack(img), np.stack(vis)


def recognize_video(path, rec: Recognizer, pose=None, events: bool = True,
                    clip_option_d: bool = True) -> dict:
    """Video file -> spec section 6 dict. MediaPipe with the demo (= training) settings;
    frame time t = frame index / the file's frame rate."""
    fps, present, world, img, vis = video_poses(path, pose)
    ts = np.arange(len(present)) / fps
    return _run(ts, present, world, vis, rec, fps, "video", events, clip_option_d, img, video_aspect(path))


def video_aspect(path) -> float | None:
    """Width / height of the first decoded frame (after OpenCV applied the rotation)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    ok, bgr = cap.read()
    cap.release()
    return bgr.shape[1] / bgr.shape[0] if ok else None


def frames_from_skeleton_folder(folder, rec: Recognizer, fps: float) -> list:
    """A v2 skeleton frame-JSON folder (training extraction) -> section 2(b) frames, pose[0] chosen
    exactly as training does (quality.gate_clip, selection pose0), t = frame index / fps."""
    from src.research.quality import gate_clip
    g = gate_clip(Path(folder), rec.dcfg.quality, selection="pose0")
    out = []
    for i, p in enumerate(g["present"].astype(bool)):
        f = {"t": i / float(fps), "present": bool(p), "world": None, "vis": None}
        if p:
            f["world"] = g["world"][i].astype(np.float32).tolist()
            f["vis"] = np.nan_to_num(g["vis"][i]).astype(np.float32).tolist()
        out.append(f)
    return out
