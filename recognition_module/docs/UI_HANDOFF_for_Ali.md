# UI handoff for Ali: what the demo app does now

Taken from the code of release `recognition-v1.1` (2026-12-14). This describes the **demo pages**, not a finished product.

**Earlier app spec:** [RECOGNITION_API.md](RECOGNITION_API.md). It covers the app-facing API (`/ws`, `/api/recognize`), and it is still the one to build the app on. The demo pages use a different socket, `/ws/demo`, described here. The R3b rep count, replay and auto-end below exist **only on `/ws/demo`**.

| Page or switch | What it is | Default |
|---|---|---|
| `/` | Main demo page | on |
| `/test` | Debug page: no countdown, no rep target, can save a rep trace | on |
| `COACH_REPS_R3B=1` | **[R3B]** New rep counter. The page must connect to `/ws/demo?reps=r3b` | **off** |
| `COACH_REPS_GATE=1` | **[GATE] Demo only.** 5-second idle rule; needs R3B too. It **failed** its check on our development clips and is kept as a documented exception. Do not build the app on it | **off** |
| `COACH_FORM=1` | **[FORM]** Rule-based curl, push-up and squat feedback on heuristic rep completions | **off** |

Without a switch, the page shows the old joint-angle counter, labelled "heuristic". `GET /api/config` tells you what is on: `reps_r3b` (null = off), `reps_gate` (true/false), and `form_rules` (true/false).

## States of a set (main page)

| State | What the user sees | What ends it |
|---|---|---|
| **start** | Choose exercise or Auto-detect, webcam or upload, countdown, set length (60 s), rep target (10) | Start button |
| **countdown** | 3, 10 or 15 s (default 10; uploads always 3). Reps stay at 0 | Reaches 0 → live. Stop → back to start |
| **live, detecting** | "Detecting exercise…" with a progress bar and a best guess | `set_open` message |
| **live, set open** | Exercise name, confidence, top 3, reps, reference clip | See "How a set ends" |
| **ending** | Short wait for the server | `summary` message |
| **end** | Summary and **Download log** | Back to start |

"Live" and "set open" are different things. The set opens when the label has been stable for 3 predictions in a row (one every 0.5 s). With [R3B] a separate set tracker decides, which usually takes longer. In our few test runs it took about 3 to 7 s after the first movement.

## Rep count: it can jump

- **Old counter:** counts only while the label is stable, so it starts at 0 and misses the first reps. It keeps one count per exercise, so in Auto-detect the number can **drop** if the label changes.
- **[R3B]:** when the set opens, the counter replays up to 8 s of the live set. The number can jump, for example **0 → 3 at once**. This is correct. Show it immediately and do not animate it as three separate reps.
- **[R3B]** a rep usually appears about half a second after its peak, sometimes later.
- **[R3B]** at Stop, if it found only 0 or 1 rep, it re-checks with the joint angles. The **final number can be higher** than the last live one. Always show the number from `summary`.

## How a set ends

| Reason | Flag | Behaviour |
|---|---|---|
| Rep target reached | – | Green banner, ends 1.2 s later. A replay jump can trigger it. The final count can be above the target |
| Timer ends, or the uploaded video ends | – | Same |
| **Stop** button | – | Ends at once. Always visible, active in countdown and live |
| **Idle end** | **[GATE] demo only** | No rep with a joint movement of 20° or more for 5 s (the page reacts after about 6.5 s). Never before the first such rep. A pause between reps can also trigger it |

## Messages on `/ws/demo`

**Page → server:** `start` (`mode`, `target`, `source`, `threshold`, `set_id`, `log`), `go` (countdown over), `threshold`, `stop`, `idle`. Frames are binary: float64 time, uint32 `set_id`, then a JPEG. Ignore any reply whose `set_id` is not the current one.

| State | Message | Fields you need |
|---|---|---|
| Start to live (every frame) | `frame` | `t`, `phase`, `pose` {`img`, `vis`} or null, `pose_fps`, `full_body`, `angle`, `reps` and `rep_event` (**old counter**), `form` (`FormResult`, only on a heuristic rep when `COACH_FORM=1`), `rep_exercise`, `detect` {`open`, `votes`, `need`, `progress` 0–1} |
| Start to live (every 0.5 s) | `pred` → `pred` | `status`: `warming`, `ok`, `not_moving`, `no_body`. With `ok`: `label`, `conf`, `not_sure`, `stable`, `top3`, `probs`, `speed`, `mismatch` (not the chosen exercise). `form` is always null for now |
| Live, once | `set_open` | `label`, `reps` (show it at once), `movement_to_open_s` |
| Live, on change **[R3B]** | `reps_new` | `count`, `set_open`, `label` |
| Live, once **[GATE]** | `idle_end` | Only `set_id`. The page must then end the set itself |
| End | `summary` | `exercise` (null = not recognised), `reps` (old counter), `seconds`, `not_sure_pct`, `not_moving_pct`, `detection`, `log` (file name for `/api/run_log/<name>`, or null) |
| End **[R3B]** | `summary.reps_new` | `count` (**show this one**), `count_a`, `fallback`, `sets`. **[GATE]** adds `count_r3b` (count without the rule) and `idle_end` |
| Any | `error` | `message`; `t` if a frame failed |

If the connection drops during a set, the server forgets the set. The page reconnects and starts it again.

## Slow pose warning (`/test` only)

`/test` shows "Pose is slow" when fewer than 12 frames per second were processed over the last 3 s. It starts 2 s into a run. The page works this out itself; there is **no server message** for it. The main page only shows the Pose number, so the app should add its own warning. At about 5 fps we saw many false "no body" results.

## Known limits

- **No "not exercising" class.** The model always picks one of 10 exercises. Walking or standing is often called a biceps curl. "Not moving" is a speed rule, not the model.
- **[R3B] counts false reps** when a person stands still or moves around, for example after the last rep. Ask users to start after the countdown and press Stop right after the last rep.
- **[R3B] does not check the exercise.** If the user chose curls but does pushdowns, those reps still count. Only a "Looks like…" banner appears.
- **Curls:** on our development clips the average error is 1.4 reps per set, with slight over-counting. Some sets are off by more.
- **R3b settings are frozen.** Please do not change them or add smoothing to the count in the app. They were fixed on trimmed clips (average error 0.97 reps on the clips used to tune it). Live use is not validated.
- **One exercise per set** in the summary, even if the user did two.
- The skeleton hides joints the pose model is less than 50 % sure of. This is intended.
- Form scoring is experimental and feature-gated (`COACH_FORM=1`) for curl, push-up and squat. It is not yet connected to R3b rep windows and is not a measured clinical or coaching result.
