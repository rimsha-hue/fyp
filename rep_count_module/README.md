# Rep counting module

**Since 2026-12-17 the demo shows the full-cycle counter** (`src/live/cycle_counter.py`): error 0.74 reps per set on new people,
against 0.99 for R3b, and no reps while standing still. Results and limits:
[Stage 18](../recognition_module/results/stage_18_live_fixes/README.md). With the form check on, half reps are shown but not counted. R3b no longer runs next
to it (it needed 0.4-0.8 s of model time per second); `COACH_REPS_CYCLES=0` brings it back. Its files are unchanged.

## R3b

R3b was frozen on 2026-12-14. It needs the recognition model's features, so its code lives in
[`../recognition_module/`](../recognition_module/):

| File (in `recognition_module/`) | What |
|---|---|
| `src/live/counters_r3b.py`, `counters.py`, `periodicity.py` | the counter: repeating pattern in the model features, with a joint-angle check when it finds 0 or 1 rep |
| `src/live/set_tracker.py` | when a set starts and ends |
| `demo_app/backend/live_reps_r3b.py` | the live version used by the demo (`COACH_REPS_R3B=1`) |
| `results/stage_11_reps/r3b/frozen_config.json` | frozen settings and code hashes. **Do not change these files** |
| `results/stage_11_reps/r3b/README.md` | results per exercise |
| `scripts/replay_rep_trace.py` | replays a trace saved on the `/test` page, to see why a count was wrong |

**Result:** average error 0.97 reps per set on 245 development sets. These are the sets it was tuned on, so the number is
optimistic. It is frozen for trimmed clips; live use is not validated.

**One-time Fit3D test (2026-12-14): FAIL.** Average error 1.23 reps [0.92, 1.54] on 96 full videos of 4 new people, limit 1.0; it counts about one rep too many, and always answering 5 scores 0.04. Fit3D has 5 of the 10 exercises and almost only 5-rep sets, so it cannot validate counting on its own.

**Known problems:** it counts false reps when a person stands still or walks. Two fixes were tried and both failed their
own rule on the development sets (`r3b_guard/`, `r3b_gate/`). The second one is available for demos only, with
`COACH_REPS_GATE=1`.

The other counters tried before R3b are not shipped. `counters.py` also contains the TW-FINCH method, which needs a
third-party package that is not included.
