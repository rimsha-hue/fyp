# Coach Vision: live exercise recognition demo

A local demo of our exercise recognizer (EfficientGCN-B0, 10 classes) with a split coaching layout:
you on the left (webcam or an uploaded video) with your skeleton, a reference on the right, and
the recognised exercise, top-3, reps and speed in the bottom bar. Research prototype; everything
runs on this machine.

## Run

From `recognition_module/`, in the project venv:

```powershell
.\.venv\Scripts\python.exe -m pip install -r demo_app\requirements-demo.txt   # once (fastapi, uvicorn)
.\.venv\Scripts\python.exe -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in Chrome or Edge and allow the camera. Start-up takes about 10 s
(MediaPipe + model warm-up). The server binds to 127.0.0.1 only.

Tests (the parity test uses `cuda:0` and takes about 1-3 minutes):

```powershell
.\.venv\Scripts\python.exe -m pytest demo_app/tests -s
```

## Recognition test page

http://127.0.0.1:8000/test (same server) tests recognition only: webcam or a video file, skeleton
overlay, current label + confidence, top-3 and all-class probabilities, status (ok / uncertain /
not moving / no body), a prediction timeline, camera / pose fps, frame latency, model time per
prediction, and a CSV log of every prediction (built in the browser on request). No reps, no
reference clip. Video files play at 0.25x / 0.5x / 1x; timestamps are video time, so the model
sees the true motion speed at any playback rate, and slower playback gives more pose frames per
second of video. Files are processed in memory and never saved. Do not use Stage 9 test clips here.

## Model

The **frozen final B1 models** in `results/final_b1/` (`final_b1_s0_last.pt`, `final_b1_s1_last.pt`;
EfficientGCN-B0 trained on 504 dev clips, seeds 0 and 1, see that folder's README), with the
**option (d)** prediction rule: each window's logits = mean of the window and its left/right mirror
(`scripts/eval_tta.mirror_batch`, imported), averaged over the two seeds (order of
`eval_tta.option_logits`). Offline, (d) also uses every window (stride 1) of a clip; live, a new
window ends every 0.5 s and the 5-prediction majority vote plays the role of the clip average.
Test (opened once, 113 clips): macro-F1 0.982 [0.946, 1.000], accuracy 0.982. Settings:
`config/demo.yaml -> model` (the old single-fold model is listed there in a comment).

The parity test checks the first model without mirror against the eval code
(`rec.window_logits(ds, single=True)`). Its streaming report uses fold-2 clips, which are now
training clips of the final models, so it measures live-vs-offline agreement, not accuracy.
The "Not moving" threshold (0.08) and the 0.7 confidence threshold were set with the old model.

The class list and every preprocessing setting are read from the run's `run_config.json`. The
demo refuses to start if the rebuilt data config does not hash to the run's `cache_key`.

## Pipeline (same code as training)

| step | where | reused from |
|---|---|---|
| pose | Python, CPU, 2 landmarker instances | `src/pipeline/extract_frame_skeletons.create_landmarker`: heavy model, IMAGE mode, num_poses=2, all confidences 0.5, **pose[0]** world landmarks. Checked at start-up against the `extraction` block of the v2 JSONs (model SHA-256 included). |
| preprocessing | backend | `src/research/preprocess.preprocess_clip` (gap fill, savgol, 30 fps, mid-hip/torso normalisation, velocity, bones, masks) |
| windows | backend | `src/research/dataset_v2.WindowDataset` (eval mode), 60 frames, min 50% present |
| model | backend, `cuda:0` | `src.model.create` with the same arguments as `scripts/train_research.py` |

The browser never runs a pose model. It only draws what the backend sends.

**Live path:** the browser sends JPEG frames with a timestamp and the current `set_id` (at most
2 in flight, extra frames are dropped). Every "start" gets a new `set_id`; frames of an older set
that are still in flight are dropped, so their timestamps never reach the new set. Every 0.5 s the backend puts the last 3 s of pose[0] world landmarks on a 30 fps
grid (linear interpolation across gaps of 0.2 s or less), runs `preprocess_clip` on that buffer,
classifies the last 60-frame window (2 s), and takes a majority vote over the last 5 predictions.

**Known train/live difference:** training normalises (clip-median torso length) and smooths
(centred Savitzky-Golay) over the **whole clip**; live does both over the **3 s buffer**. The
parity test measures the effect (below).

## Parity test (`tests/test_parity.py`, report in `tests/reports/parity_report.json`)

Dev clip `squat/squat_20` (fold-2 validation, never test), model on `cuda:0`:

| check | result |
|---|---|
| pose settings = training extraction | identical (heavy, IMAGE, 2 poses, 0.5, same model hash, MediaPipe 0.10.35) |
| demo MediaPipe on the saved frames vs skeletons_v2 JSON | 233/233 frames, max diff 0.0 (image and world) |
| demo whole-clip preprocessing vs `build_clip` and the training cache | identical |
| demo windows + forward vs `train_research.predict` (eval code) | 13 windows, max logit diff 0.0, same window and clip predictions (squat) |
| **streaming** (rolling buffer) vs eval windows, all fold-2 val clips | **97.1%** agreement at native fps (579 predictions, 56 clips); **95.7%** at a simulated 13 fps (534 predictions). Live correct 89.5% vs eval windows 89.6% |

The streaming numbers are raw (unvoted) predictions compared with the eval window that has the
nearest end time. They are reported, not asserted. Five val clips are shorter than one window
plus the 2 s warm-up and give no live prediction.

## Speed (this laptop)

- MediaPipe heavy, IMAGE mode, CPU: **~86 ms/frame** median (p90 97 ms; JPEG decode + pose on
  960 x 540 JPEG frames as the browser sends them, 1 worker), about 11.5 fps with one instance,
  15.9 fps with 2 (measured 2026-11-25, `results/stage_12_recognition_export/cpu_benchmark.md`;
  an earlier measurement gave 77 ms). With 2 instances the server processed **~15-18 fps** in the smoke tests, with a
  round-trip of **~90-95 ms** median (localhost).
- Model + preprocessing every 0.5 s (final A2, same architecture, option d = 4 forward passes; measured 2026-11-25,
  `results/stage_12_recognition_export/cpu_benchmark.md`): pre-processing ~15 ms; model ~84 ms
  median on the CPU (8 torch threads) and ~57-71 ms on the RTX 3080 (per-call overhead, not
  compute); ~160 ms median per update on the CPU while MediaPipe runs.
- The recognised label lags the movement by about 2-3 s (2 s window + vote).
- Under heavy CPU load, gaps between processed frames can exceed 0.2 s. They then count as
  missing, and the prediction may say "no body" or become less accurate (seen once at warm-up).

## What is on screen

- **Left:** your webcam (mirrored) or the uploaded video, with the skeleton from the backend:
  white bones, joints as dots, joints with visibility < 0.5 hidden. Optional **angle arc** with
  degrees (3D angle from world landmarks) on the key joint of the current exercise (knee for
  squat, elbow for curls/pushdown/push-up/dips/pull-up, shoulder for lateral raise, hip for
  deadlift/leg raises; none for chest fly).
- **Top-left:** set timer, counting down from 60 s (webcam) or showing elapsed video time (upload).
- **Top-right:** menu with exercise select (restarts the countdown during a set), confidence
  threshold slider (default 0.70), right-pane toggle (reference clip / skeleton only), angle-arc
  toggle, and model / pose info.
- **Right:** a reference clip of the target or recognised exercise. There is one dev clip per
  class from fold 2's validation set, never the test set (`config/reference_clips.json`); only
  these files are served by `/ref/...`. Alternatively, the same clip's skeleton (pose[0] from
  skeletons_v2) on a dark background.
- **Top centre banner** (one sentence, ~3 s, system states only): "Hold still, starting"
  (neutral), "Step back so your whole body is visible", "Not sure which exercise",
  "Looks like <X>" (target mode; all amber), "Set complete" (green).
- **Bottom bar:** recognised exercise and confidence (big; **"Not sure"** in grey when the voted
  confidence is below the threshold), top-3 bars with the threshold marker, reps `n/target`
  (labelled *heuristic*; with `COACH_REPS_R3B=1` plain *Reps* from the R3b counter, old count underneath), camera fps, pose fps, latency, model device.
- **"Detecting exercise…"** with a progress bar (half = the first 2 s window, half = the votes in a row) from the
  first frame until the set opens, i.e. the label is stable. Display only; the 3-vote rule is unchanged. The reference
  clip of the current best guess is fetched meanwhile. `backend/detection.py` also measures the time from the first
  movement to the set opening (`detection` in the summary message).
- **Flow:** start screen (auto-detect or a target exercise; webcam or upload; set length;
  rep target; countdown 3, 10 or 15 s, default 10, to walk into position; uploaded videos always use 3 s) ->
  countdown -> live set (both counters start only here) -> end screen (exercise, reps, time, % of windows with the
  target label / majority label, % "not sure") -> back to start.

## Rep counting

**The shown count** comes from the full-cycle counter (`src/live/cycle_counter.py`), see
[Stage 18](../results/stage_18_live_fixes/README.md). `COACH_REPS_CYCLES=0` goes back to the counters below.

### Old heuristic

`config/reps.yaml` holds, per class, the angle signal (joint triplet or "angle between upper
arms"), `rest` / `active` hysteresis thresholds, minimum swing and minimum time between reps.
The signal comes from world landmarks on the more visible side and is EMA-smoothed. A rep is
rest -> past `active` (peak) -> back past `rest`.

- **Start values only.** They were set from the angle range of each class's reference clip,
  because MediaPipe world-landmark angles do not reach textbook values (the curl elbow rarely
  goes below ~85°). On the reference clips the counter agrees with an independent
  `scipy.signal.find_peaks` count for 8/10 classes. It has not been checked against hand-counted
  reps.
- Reps are counted **only while the recognised class is stable** (3 consecutive confident votes
  of the same label; in target mode it must also equal the target). A set therefore loses the
  first ~3.5 s (2 s window + votes), usually 1-2 reps.

### R3b counter (`COACH_REPS_R3B=1`, default off)

The main page then shows the frozen R3b counter (`results/stage_11_reps/r3b`: method A on the model features, plus a
joint-angle check at Stop if A found 0 or 1), in the bar and in the summary; the old count stays visible next to it. The
counter was frozen with the final B1 models, the default. A set opens when the set tracker says so,
and the reps done before that (up to 8 s back) are counted as soon as it opens. The counter sees the live set only, not
the countdown. It was frozen on trimmed clips: live use is not validated, and it can count movement that is not exercise.

**5 s rule (`COACH_REPS_GATE=1` as well, default off, demo only).** A rep in which no joint angle moved 20 degrees counts
only within 5 s of one that did, and the main page ends the set when no such rep has come for 5 s (it waits 1.5 s more for
late confirmations). It **failed** its dev rule and is used as a documented exception:
`results/stage_11_reps/R3B_GATE_DEMO_EXCEPTION.md`. Pauses of more than 5 s between reps end the set. The summary and the
run log also show R3b's own count.

The **Stop** button ends a live set at once; in the countdown it goes back to the start screen.

## "Not moving" (a rule, not the model)

If the **mean speed of the visible joints over the last window (2 s)** is below
`stream.not_moving.threshold` in `config/demo.yaml`, the bottom bar shows grey **"Not moving"**
(with "rule ... (not the model)" under it) instead of a label, the model is not run for that
window, the votes are cleared and reps pause. Speed is measured on the model's normalised joints
(torso lengths per second, so it does not depend on the distance to the camera), only on joints
with visibility >= 0.5, after a 15-frame (0.5 s) moving average. The bottom bar shows the current
value as "Motion", and the end screen shows the share of "not moving" predictions.

**Threshold 0.08 torso/s, chosen from data:**

| measurement | value |
|---|---|
| still body: MediaPipe heavy on 60 noisy copies (Gaussian sensor noise sigma 2 and 5, JPEG q85, ±2% brightness) of one frame from each of 5 dev clips, 10 windows | max **0.060**, mean 0.035 |
| real exercise: all 3,171 eval windows of the 291 dev clips | 0.63% below 0.08 (worst class chest fly 3.2%, mostly end-of-range pauses); 0.10 would flag 1.4% (leg raises 6.5%) |
| live path on fold-2 val clips (parity test, `rule_not_moving_pct`) | 1.39% of windows at native fps, 0.56% at 13 fps |

Why the smoothing: without it a still body measured 0.15-0.46 torso/s (MediaPipe IMAGE mode
detects every frame independently and the depth axis is noisy), which overlaps the slowest real
exercise windows (0.19-0.55), so no threshold could separate them. Why visible joints only:
off-screen joints (often the legs in upper-body exercises) are guessed by MediaPipe and jitter
by ~1 torso/s.

Limits: the "still" measurement has no natural sway (a real person standing still moves a
little more), and slow controlled reps or long pauses can be flagged. If that happens, lower the
threshold; if standing still is not caught, raise it (watch "Motion" in the bottom bar).

## Robustness rules

- **No body in view** (no usable window): the votes are cleared and the class is no longer
  "stable", so reps pause; counting resumes after 3 fresh confident votes.
- Whenever counting pauses, the rep counter forgets its half-done rep and its smoothed signal.
- **Connection lost** during a set: the page reconnects, shows "Connection lost, set restarted"
  and starts the set again with a new countdown (the server keeps no state across connections).
- Predictions run in one worker thread per connection (snapshot of the buffer taken on the
  event loop), so a slow prediction never blocks frames.
- Bad control messages get an `error` reply and the connection stays open; a frame that fails
  in the backend is logged and answered with an `error` (shown as a banner).

Automated regression tests: `tests/test_session.py`, `tests/test_app_ws.py`.
Manual checks for the browser-only fixes:
1. *Restart right after "Set complete"*: set Rep target = 2, do 2 reps; while the green banner
   shows (within ~1 s) pick another exercise in the menu. Expected: the new countdown runs and
   the new set continues; no summary appears for it.
2. *Connection lost*: start a set, then stop the server (Ctrl+C) and start it again within a
   few seconds. Expected: amber "Connection lost, set restarted", a new countdown, reps back at 0.

## Privacy

Webcam frames and uploaded videos are decoded in memory and never written to disk. The upload
is played by the browser from a local object URL and sent frame by frame like the webcam.

Each finished set on the main page leaves a **run log** in `workdir/run_logs/` (not in git) with times, fps, labels,
confidences, rep counts and the time from first movement to set open: no images, no landmarks. **Download log** on the
summary screen saves the same file. Format: `backend/run_log.py`. Delete the folder at any time.

## Form feedback (`COACH_FORM=1`)

Every finished rep is graded by `src/form_rules/grade.py`. Frame messages carry `form` (checks of the last rep), `cue` (at most one:
`id`, `text`, `joints`, `trial`, `rep_idx`) and `curl` (the whole set: counts, reps, `refused` movements with the reason, series). The
name `curl` is historical; it is sent for all 10 exercises. There is no form score in percent, on purpose.

## Files

```
demo_app/
  config/demo.yaml              checkpoint, device, pose settings, stream and UI settings
  config/reps.yaml              rep-counting heuristic per class
  config/reference_clips.json   generated by backend/pick_reference_clips.py
  backend/app.py                FastAPI app, routes, WebSocket
  backend/pose.py               MediaPipe wrapper + settings check
  backend/recognizer.py         model loading, whole-clip and streaming paths, voting
  backend/reps.py               old rep counter
  backend/session.py            per-connection set state, summary
  backend/form_hooks.py         switches and per-rep form scorer
  backend/pick_reference_clips.py
  static/                       index.html, styles.css, app.js, draw.js
  tests/                        test_parity.py, test_reps.py, reports/parity_report.json
```
