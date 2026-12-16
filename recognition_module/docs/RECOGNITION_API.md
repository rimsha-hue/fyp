# CoachVision exercise recognition: API and I/O contract

For Ali (app, Supabase) and Mudassir (form rules, Python service, latency).
Code: `src/inference/recognize.py` (Python API), `scripts/recognize.py` (CLI),
`POST /api/recognize` and WebSocket `/ws` in `demo_app/backend/app.py`. Tests:
`tests/test_inference.py`, `demo_app/tests/test_app_ws.py`. Items marked **to confirm** are not settled.

Field names follow the rep-counting contract `src/live/contracts.py` (`RecognitionEvent`,
`SetEvent`), so recognition, rep counting and form rules exchange the same messages.

## 1. Model

| Item | Value |
|---|---|
| Model | EfficientGCN-B0, frozen final **B1** models `results/final_b1/final_b1_s0_last.pt`, `final_b1_s1_last.pt` (since `recognition-v1.1`; before: final A2, `final_a2:4bd0704b:6aa30435`). The message format did not change |
| Rule | option (d): each window averaged with its left-right mirror, then over the 2 seeds |
| `model_version` | `"final_b1:" + first 8 hex of each checkpoint's SHA-256` = `final_b1:f3547086:4d0ab36c`. Loading fails if a SHA-256 is not the one in `results/final_b1/README.md`. Store it with every session (FR-REC-05). |
| Model input | 19 joints (18 body joints incl. `mid_hip`, `mid_shoulder`, plus `nose`; no face, no hands), MediaPipe **world** coordinates, resampled to **30 fps**, windows of **60 frames (2 s)** |
| Settings | read from `demo_app/config/demo.yaml` (`model`, `pose`, `stream`, `ui`); not repeated in code |

**The 10 classes, in model order** (index 0 to 9, from `results/final_b1/run_config_s0.json`):

```
0 barbell_biceps_curl   1 chest_fly_machine   2 deadlift   3 lateral_raise   4 leg_raises
5 pull_up               6 push_up             7 squat      8 tricep_dips     9 tricep_pushdown
```

`probs` is always a list of 10 numbers in this order. App display names: **to confirm** (Ali).

## 2. Inputs (one of the two)

**(a) Video file** (mp4 / avi / mov, anything OpenCV can read). The service runs MediaPipe itself.
Frame time `t` = frame index / frame rate stored in the file.

**(b) Skeleton frames** (JSON), one entry per camera frame, oldest first:

```json
{"frames": [
  {"t": 0.000, "present": true,  "world": [[0.01, -0.62, -0.25], "... 33 rows of [x, y, z]"], "vis": [0.99, "... 33 values"]},
  {"t": 0.033, "present": false, "world": null, "vis": null}
]}
```

| Field | Meaning |
|---|---|
| `t` | capture time of the frame, seconds (any start value; must not go backwards) |
| `present` | `true` if MediaPipe found a person in this frame |
| `world` | 33 x 3 MediaPipe **world** landmarks of the first pose (`pose_world_landmarks[0]`), metres. `null` if not present. |
| `vis` | 33 visibility values of the same pose. `null` if not present. |

This is `FrameSample` from `contracts.py` without `img` (image landmarks are only for drawing; they
may be sent and are ignored). For a file, an optional top-level `"fps"` gives the capture frame rate
used by `clip_option_d` (section 6); without it, 1 / median frame interval is used.

**MediaPipe settings must be exactly the training ones** (`demo_app/backend/pose.py`, checked at
start-up against the `extraction` block stored in the training skeleton files):

| Setting | Value |
|---|---|
| Model | `pose_landmarker_heavy` (`models/pose_landmarker_heavy.task`, SHA-256 `64437af8...`) |
| mediapipe version | 0.10.35 |
| Running mode | IMAGE (each frame on its own, no tracking between frames) |
| `num_poses` | 2, and **pose index 0** is used |
| detection / presence / tracking confidence | 0.5 / 0.5 / 0.5 |

Any other pose model (lite or full, MediaPipe on the phone, another library) gives different
landmarks and is **untested**.
Phone frame rate: **to confirm (>= 15 fps needed)**. Frames are put on a 30 fps grid inside the
service, so the input rate may vary. Gaps up to 0.2 s are interpolated; longer gaps stay missing.
Whether the phone sends video frames or landmarks: **to confirm** (SRS FR-SVC-01 says frames).

## 3. Output per prediction: `RecognitionEvent` (every 0.5 s)

Live, a prediction is made on the first frame that arrives at least 0.5 s after the previous
prediction. It classifies the last 2 s (the window ending at that frame). For a file, the same is
simulated on the frame times, so a file gives the same events the live demo would.

```json
{"type": "recognition", "t": 12.5, "window": [10.5333, 12.5], "status": "ok",
 "raw_label": "squat",
 "probs": [0.0011, 0.0004, 0.0213, 0.0009, 0.0031, 0.0006, 0.0102, 0.9558, 0.0049, 0.0017],
 "voted_label": "squat", "voted_conf": 0.9412, "stable": true,
 "top3": [["squat", 0.9412], ["deadlift", 0.0265], ["push_up", 0.0118]],
 "set": {"set_id": 1, "label": "squat", "label_conf": 0.9375, "t_start": 3.0333, "t_end": null},
 "model_version": "final_b1:f3547086:4d0ab36c"}
```

(Numbers are illustrative.)

| Field | Meaning |
|---|---|
| `t` | time of the prediction = time of the last frame in the window (s) |
| `window` | `[t0, t1]` of the classified window: `t1 = t`, `t0 = t - 59/30` (60 grid points at 30 fps) |
| `status` | see table below |
| `raw_label` | top class of **this** window alone. `null` unless status is `ok` / `uncertain`. |
| `probs` | the 10 class probabilities of **this** window (option d, softmax), model order. `null` unless `ok` / `uncertain`. |
| `voted_label` | majority vote over the last 5 predictions (tie: the most recent). This is the label to show. |
| `voted_conf` | mean probability of `voted_label` over those (up to) 5 predictions |
| `stable` | `true` when `voted_label` has been the same for 3 predictions in a row, each with `voted_conf >= 0.7` |
| `top3` | 3 best classes of the mean probabilities over the same (up to) 5 predictions, `[[label, p] x 3]`. Not in `contracts.py`; extra field. |
| `set` | the set this prediction belongs to (section 5), or `null`. Extra field, not in `contracts.py`. |
| `model_version` | see section 1 |

**Alias note.** The app may call these `label` and `confidence`: `label` = `voted_label`,
`confidence` = `voted_conf`. The JSON uses only the contract names.

**Status values** (`contracts.RECOGNITION_STATUS`):

| `status` | When | What the app / form rules do |
|---|---|---|
| `warming` | less than 2 s of input since the start | show "Starting..." |
| `ok` | model ran, `voted_conf >= 0.7` | show the label; form rules may run (FR-FORM-05) |
| `uncertain` | model ran, `voted_conf < 0.7` | show "Not sure"; no form feedback |
| `not_moving` | idle rule: mean joint speed over the window < 0.08 torso lengths/s (a rule, the model is **not** run) | show "Not moving"; votes are cleared |
| `no_body` | no usable pose in the window | show "No person found"; votes are cleared |

`uncertain` note: the live recognizer (`demo_app/backend/recognizer.py`, `StreamRecognizer`)
does not have an `uncertain` status of its own. It returns `ok` with `not_sure = true`. The API
reports that case as **`uncertain`**. Nothing else changes: same threshold (0.7), same vote.
For `not_moving` and `no_body`, `raw_label`, `probs`, `voted_label` are `null`, `voted_conf` 0,
`stable` false, `top3` empty.

Fixed settings (from `demo.yaml`, not changed by this API): prediction every 0.5 s, buffer 3 s,
vote of 5, stable after 3, threshold 0.7, not-moving 0.08.

## 4. Set events: `SetEvent`

A **set** is one continuous bout of one exercise. The API emits `SetEvent` messages exactly as
defined in `contracts.py`:

```json
{"type": "set", "kind": "open",  "set_id": 1, "t": 6.0,  "label": "squat", "label_conf": 0.9221,
 "t_start": 3.0333, "reason": "stable_label", "periodicity": null}
{"type": "set", "kind": "close", "set_id": 1, "t": 41.0, "label": "squat", "label_conf": 0.9375,
 "t_start": 3.0333, "reason": "idle", "periodicity": null}
```

| Field | Meaning |
|---|---|
| `kind` | `open` / `relabel` / `close` |
| `set_id` | 1, 2, 3 ... per video or connection |
| `t` | time the **decision** was made (prediction time), not the set boundary |
| `label`, `label_conf` | set label and its mean probability so far (section 5) |
| `t_start` | start of the set (section 5) |
| `reason` | `open`: `stable_label`. `close`: `idle`, `label_change`, `end_of_input` |
| `periodicity` | `null` in this version (filled by the rep work's tracker) |

`SetEvent` has **no `t_end`**. The end of a closed set is given in the set summary (section 6)
and in the `set` field of each `RecognitionEvent`. `relabel` exists in the contract but the
simple tracker below **never sends it**: a different stable exercise closes the set and opens a
new one. The rep work's set tracker (`rep_counting_design.md` section 4) will replace this
tracker and may send `relabel` (e.g. curl <-> pushdown).

## 5. Set start / stop rule (simple version)

Used until the rep work's set tracker replaces it. "Active prediction" = status `ok` or
`uncertain` (the model ran). "Idle prediction" = `not_moving` or `no_body`.

1. **Open.** A set opens at the first prediction with `stable = true` while no set is open.
   Its label L = that `voted_label`.
   To find `t_start`, walk back from the opening prediction over the unbroken run of active
   predictions (it stops at an idle or warming prediction, and at windows starting more than **6 s
   before** the opening prediction or before the previous set's `t_end`). `t_start` = `t0` of the
   window of the earliest prediction in that run with `raw_label = L` (so `t_start >= t - 6`),
   and never before the previous set's `t_end`. (A run of `raw_label = L` only would fail when the
   opening window itself has another raw label, which the vote allows.)
2. **Stay open.** Uncertain predictions, and predictions of another label that is not stable,
   do not close the set.
3. **Close on idle.** The set closes at the first prediction where idle predictions have lasted
   **5 s** (from the first idle prediction of the current idle run to now, with no active
   prediction in between). `reason = "idle"`.
4. **Close on label change.** When `stable = true` with a `voted_label` different from the set's
   opening label, the set closes (`reason = "label_change"`) and a new set opens at the same
   prediction (rule 1).
5. **End of input** (end of file, or connection closed): an open set closes, `reason = "end_of_input"`.
6. **`t_end`** = `t1` of the window of the **last** active prediction with `raw_label` = the
   set's opening label.
7. **Set label** = class with the highest **mean of class probabilities** over the set's
   active predictions (from the first prediction used for `t_start` to the one that gives
   `t_end`); `label_conf` = that mean probability. This is the live version of option (d). It is
   normally the opening label; if it differs, the summary reports the mean-probability label.

## 6. Output for a whole video or skeleton file

```json
{"model_version": "final_b1:f3547086:4d0ab36c",
 "classes": ["barbell_biceps_curl", "...", "tricep_pushdown"],
 "status": "ok",
 "input": {"kind": "video", "frames": 1800, "frames_with_body": 1792, "duration_s": 60.0, "fps": 30.0},
 "sets": [
   {"set_id": 1, "label": "squat", "label_conf": 0.9375,
    "top3": [["squat", 0.9375], ["deadlift", 0.0301], ["push_up", 0.0122]],
    "t_start": 3.0333, "t_end": 35.5, "n_predictions": 66}
 ],
 "set_events": ["... SetEvent dicts, section 4"],
 "events": ["... RecognitionEvent dicts, section 3, one per 0.5 s"],
 "clip_option_d": {"label": "squat", "probs": ["... 10 values"], "logits": ["... 10 values"], "n_windows": 1741}}
```

| Field | Meaning |
|---|---|
| `status` | `ok`, or `no_body` if no person was found in any frame |
| `input` | `kind` (`video` / `skeleton`), `frames`, `frames_with_body`, `duration_s`, `fps` |
| `sets[]` | one entry per set: `label` / `label_conf` / `top3` from the mean class probabilities over the set (rule 7); `n_predictions` = active predictions in that mean |
| `set_events` | the `SetEvent` stream, in time order |
| `events` | the `RecognitionEvent` stream (can be left out, section 7) |
| `clip_option_d` | **offline** whole-clip result, the exact Stage 9 rule: every 60-frame window at stride 1 of the whole clip, each averaged with its mirror, window logits averaged per clip, then over the 2 seeds; `logits` = those clip logits, `probs` = their softmax. Checked against `scripts/eval_test_final.option_d` on 3 dev clips (max abs logit difference 9.5e-7). It assumes the whole input is **one** exercise. It is for comparing offline vs live on the same clip; the app should use `sets`. |

Alias note for summaries: `confidence` = `label_conf`.

Live (`/ws`) and a file use the same code (`LiveRecognition`: recognizer, vote, thresholds and
set tracker), so the `events` and `set_events` of a file are what `/ws` sends for that recording
when its frames arrive with the same times. Known difference to training: the
training code normalises and smooths over the whole clip, live does it over the 3 s buffer
(this is the reason `clip_option_d` exists).

**Error / edge cases**

| Case | Result |
|---|---|
| No person in any frame | HTTP 200, `status: "no_body"`, `sets: []`, `set_events: []`, `clip_option_d: null`, all events `warming` / `no_body` |
| Shorter than 2 s | HTTP 200, `status: "ok"`, events all `warming`, `sets: []`, `clip_option_d` from the windows the training code builds for a short clip (`null` if it builds none) |
| Body found in some frames only | normal output; gaps give `no_body` events |
| Video cannot be opened / decoded | HTTP 422 `{"detail": "cannot read video"}` (or `"... (no frames)"`, `"... (no frame rate)"`) |
| Neither or both of video and frames given; frame with `present: true` but `world` missing or not 33 x 3; `t` going backwards | HTTP 400 `{"detail": "<what is wrong>"}` |

## 7. Python, CLI and HTTP

Python (`src/inference/recognize.py`):

```python
from src.inference.recognize import load_recognizer, recognize_video, recognize_skeleton
rec = load_recognizer(device="cpu")            # or "cuda:0"; checks both SHA-256 values
out = recognize_video("clip.mp4", rec)          # dict as in section 6
out = recognize_skeleton(frames, rec)           # frames = list of section 2(b) dicts
```

CLI:

```
python scripts/recognize.py --video clip.mp4 [--device cpu] [--out out.json]
python scripts/recognize.py --skeleton frames.json [--device cpu] [--out out.json]
```

HTTP (the demo server, `uvicorn demo_app.backend.app:app`, http://127.0.0.1:8000):

`POST /api/recognize`, one of

- `multipart/form-data` with the file in field `video`,
- the raw video as the body (`Content-Type: video/mp4`, `video/*` or `application/octet-stream`), or
- `application/json` with body `{"frames": [...], "fps": optional}` (section 2b).

Query options: `events=true|false` (default `true`; `false` leaves out the per-0.5 s list),
`clip_option_d=true|false` (default `true`).

```
curl -F "video=@squat_test.mp4" "http://127.0.0.1:8000/api/recognize?events=false"
```

```json
{"model_version": "final_b1:f3547086:4d0ab36c", "classes": ["..."], "status": "ok",
 "input": {"kind": "video", "frames": 900, "frames_with_body": 900, "duration_s": 30.0, "fps": 30.0},
 "sets": [{"set_id": 1, "label": "squat", "label_conf": 0.9375,
           "top3": [["squat", 0.9375], ["deadlift", 0.0301], ["push_up", 0.0122]],
           "t_start": 1.0333, "t_end": 29.9667, "n_predictions": 56}],
 "set_events": [{"type": "set", "kind": "open", "set_id": 1, "t": 3.0, "label": "squat",
                 "label_conf": 0.9221, "t_start": 1.0333, "reason": "stable_label", "periodicity": null},
                {"type": "set", "kind": "close", "set_id": 1, "t": 29.9667, "label": "squat",
                 "label_conf": 0.9375, "t_start": 1.0333, "reason": "end_of_input", "periodicity": null}],
 "clip_option_d": {"label": "squat", "probs": ["... 10 values"], "logits": ["... 10 values"], "n_windows": 841}}
```

OpenCV can only read video from a file, so an uploaded video is written to a temporary file,
read, and deleted when the request ends (also on errors). Nothing else is stored.

**Live: WebSocket `/ws`** (for the mobile app). One connection = one stream. Messages are the
contract classes as JSON (`to_json()` of `src/live/contracts.py`, plus `top3` and `set` on
recognition events).

| Direction | Message |
|---|---|
| client -> server, binary | 8 bytes little-endian float64 capture time `t` (s), then one JPEG frame. The server runs MediaPipe (section 2 settings). |
| client -> server, text | `{"type": "frame", "t", "present", "world", "vis"}` (section 2b), if landmarks are computed elsewhere |
| client -> server, text | `{"type": "end"}`: close an open set (`reason: "end_of_input"`) and send a summary; the stream then starts fresh |
| client -> server, text | `{"type": "reset"}`: forget everything, no reply |
| server -> client | `{"type": "frame", "t", "present", "world", "img", "vis"}` (`FrameSample`) for every JPEG frame processed, for drawing the skeleton and as a receipt. Leave out with `/ws?frames=false`. |
| server -> client | `{"type": "recognition", ...}` (`RecognitionEvent`, section 3) every 0.5 s |
| server -> client | `{"type": "set", ...}` (`SetEvent`, section 4) when a set opens or closes |
| server -> client | `{"type": "summary", "sets": [...], "model_version", "frames", "frames_with_body"}` after `end` |
| server -> client | `{"type": "error", "message", "t"?}` (bad message, or a frame that failed); the connection stays open |

Flow control: keep at most 2 JPEG frames waiting for their `frame` reply (`stream.max_in_flight`
in `demo.yaml`); frames beyond that are dropped by the server, so latency does not build up.
`t` must be the capture time on the phone, not the arrival time.

The demo pages (`/` and `/test`) use their own protocol on **`/ws/demo`** (countdown, reps,
summary of the coaching demo; module docstring of `app.py`). It is kept for the demo only;
the app uses `/ws`. The other routes (`/`, `/test`, `/api/config`, `/ref/...`) are unchanged.

### Deployed server: tokens and health

On a deployed server (`COACH_ENV=production`, `deploy/README.md`) only `/healthz`, `/ws` and `/api/recognize`
answer. `/ws` and `/api/recognize` need a token: the header `Authorization: Bearer <token>`, or `?token=<token>`
when a WebSocket client cannot set headers. The token is an API key from the server's settings or the user's
Supabase access token. A refused WebSocket handshake gets HTTP 401 (token), 503 (too many live streams) or 404.
`GET /healthz` (no token) returns `{"status": "ok", "model_version", "device", "pose_workers", "live_streams"}`.
Locally, with none of these settings, nothing changes.

## 8. Speed (measured 2026-11-25 with final A2, the same architecture; i9-11900H laptop)

Details: `results/stage_12_recognition_export/cpu_benchmark.md`. MediaPipe heavy runs on the CPU:
86 ms per frame median (1 worker, 11.5 fps); 15.9 fps with 2 workers. Per 0.5 s update:
pre-processing ~15 ms, model (option d, 4 forward passes) ~84 ms on the CPU and ~57-71 ms on the
RTX 3080 (the GPU barely helps at this size). Whole live pipeline on the CPU: 16.3 fps (14.8-21.5
per video; NFR-PERF-02 >= 15 is borderline); one update while MediaPipe runs: 160 ms median.
Offline: ~4.5 s per second of video on the CPU, most of it pose and `clip_option_d`.

## 9. Limits (short)

Side-view curl vs tricep pushdown is the main confusion; back view is not supported; any other
movement still gets one of the 10 labels; one person only (pose index 0). The 0.7 and 0.08
thresholds were set with an older model and are **to confirm** with the final model. Details:
`LIMITATIONS.md` and `results/final_b1/README.md`.
