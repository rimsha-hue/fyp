# Stage 11: demo-only use of the 5 s movement gate (written 2026-12-14, before the live code)

**This is an exception to `R3B_GATE_RULE.md`.** That rule says the gate is not wired in if any class gets worse. On dev
4 of 10 classes got worse (one rep each in total; overall MAE 0.967 -> 0.959), so **the gate failed its rule**. Rimsha
approved demo-only use on 2026-12-14, after seeing that result. The failed result stands as reported. The gate is not
part of the frozen counter and no accuracy is claimed for it. R3b stays frozen and is what the report describes.

## What is added

- Switch `COACH_REPS_GATE=1`, default off. It works only together with `COACH_REPS_R3B=1`. Off = exactly as before.
- **Counting:** the gate of `R3B_GATE_RULE.md` section 2, unchanged (20 degrees, 5.0 s). R3b's own count is kept in the
  summary, trace and run log.
- **Idle end (main page):** once a set has had a big rep, it ends by itself when no further big rep has come for 5 s. The
  page acts 1.5 s later, because R3b confirms a rep some time after its peak (dev sets: median 0.5 s, 95 % within
  1.2 s); a big rep confirmed in that time keeps the set going. The 1.5 s affects only when the set ends, not which reps
  count. Before the first big rep the set does not end by idling: it runs to the timer, the target or Stop.
- Unchanged: the countdown starts the set, the rep target and the timer end it. New for everyone: a Stop button that is
  always visible. No first-rep step and no check that the exercise is the selected one.

Known before the test: in 25 of the 245 dev sets two big reps are more than 5 s apart, in 12 more than 6 s. Slow sets or
pauses like that can end too early.

## Live test (both must hold; main page, webcam, both switches on, 10 s countdown)

1. **Standing still:** set length 60 s, rep target 100, no exercise. At most **2** counted reps (1 per 30 s).
2. **10 reps of one exercise, then stand still:** rep target 20, set length 60 s. Count within **1** of 10, and the set
   ends by itself through the idle end, not during the 10 reps.

Each is run once. If Pose was below 12 fps on average, the run is repeated once and both are reported. If either fails,
it is reported, the switch stays off and the gate is taken out of the demo; the 20 degrees, 5 s and 1.5 s are not changed.
Two runs by one person show that the demo works, not how accurate it is.
