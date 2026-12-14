# Rep counting module

The current rep counter is **R3b**, frozen on 2026-12-14. It needs the recognition model's features, so its code lives in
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

**Known problems:** it counts false reps when a person stands still or walks. Two fixes were tried and both failed their
own rule on the development sets (`r3b_guard/`, `r3b_gate/`). The second one is available for demos only, with
`COACH_REPS_GATE=1`.

The other counters tried before R3b are not shipped. `counters.py` also contains the TW-FINCH method, which needs a
third-party package that is not included.
