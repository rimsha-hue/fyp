# Stage 11 R3b movement gate (5 s): decision rule (written 2026-12-14, before any gate code)

Second version of the movement guard, requested by Rimsha on 2026-12-14 after the first one failed on dev
(`R3B_GUARD_RULE.md` c065623; result fa5429d: MAE 0.97 -> 1.10, 7 of 10 classes worse). **This sets aside one sentence of
that rule: "no second version is tried on these sets".** The dev sets are therefore looked at twice, and a pass here is
weaker evidence than a first-time pass. There is no third version on these sets.

This file is committed alone. Nothing in it changes after the numbers are seen. R3b stays frozen: no setting, constant or
file in `r3b/frozen_config.json` changes.

## 1. Seen before writing

- The 20 degrees was chosen after seeing the live traces of 2026-12-14 (see `R3B_GUARD_RULE.md` section 1).
- The first guard's dev results: per class, per set, and the swing of every removed rep (46 of 75 under 20 degrees,
  mostly 11 to 19; 24 not measurable; 5 short segments).
- Six live traces. In the latest (stand, pushdowns, stand) the 16 false reps moved 11 degrees or less (one not
  measurable) and 3 of the 8 reps counted during the pushdowns moved 12 to 18 degrees. So keeping small reps near big
  ones was proposed with these cases in mind.
- Not computed: any dev count with the 5 s condition.
- The 5 s was given by Rimsha. It equals the set tracker's own "not moving 5 s" closing time. It is not tuned.

## 2. The gate

Every rep that method A confirms gets its swing exactly as in `R3B_GUARD_RULE.md` section 2 (`rep_swing`, unchanged).
- **Big rep:** swing >= 20 degrees. It always counts, and it opens the gate at its peak time.
- **Small rep:** swing < 20 degrees, or not measurable. It counts only if its peak is at most **5.0 s** after the peak of
  the last big rep.
- **Closing:** once 5.0 s have passed since the last big rep's peak, the set is closed for counting. Nothing counts until
  the next big rep. Before the first big rep the gate is closed too.
- Reps are judged once, in the order method A confirms them. Reps refused earlier are never added back.
- Times are capture times. The gate carries over when the set tracker closes and reopens a set. The set tracker and
  method A run on unchanged underneath, and the recognised label is not used.
- The short-clip fallback is as before: triggered by method A's own total (0 or 1), final count = max(reps that count,
  fallback).

The gate can only lower R3b's count, and never below the first guard's count.

## 3. Dev test (one run, no grid)

As `R3B_GUARD_RULE.md` section 3: 245 primary sets, the same table, traces and protocol; the R3b count must be
reproduced on all 265 sets first. In addition the first guard's count must be reproduced on all 265 sets. Never read:
Fit3D s08-s11, locked test v2, the spent Stage 9 test clips. **Every class is reported separately.**

## 4. Pass criterion (point estimates; all must hold)

1. **Overall dev MAE <= 0.97** (R3b: 0.9673).
2. **No class gets worse** than its R3b MAE (table in `R3B_GUARD_RULE.md` section 4), no tolerance.
3. **The curl trace of 2026-12-14** (16 reps by Rimsha's count, R3b 19): no further from 16 than R3b.
4. **A new standing-still run**, recorded after the gate is live: main demo page, webcam, 10 s countdown, set length
   60 s, rep target 100, no exercise, the set ends by its timer. At most **1 counted rep per 30 s** (so at most 2).

## 5. What happens

- **If any class gets worse, or 1 or 3 fails: stop and report.** The gate is not wired into the live page. The 20 degrees,
  the 5 s and everything else stay as written.
- If 1 to 3 hold: the gate goes live behind `COACH_REPS_R3B` (default off), with R3b's own count kept in the trace and run
  log. It stays provisional until 4 passes. If 4 fails, it is taken out again and reported.
- A coding error may be fixed and is then reported. A bad number is not a coding error.

## 6. Known limits

- After the last real rep, false reps can still count for up to 5 s.
- Walking or reaching can exceed 20 degrees: it counts and opens the gate.
- A set that starts with small or unmeasurable reps loses them until the first big one.
- The dev clips contain exercise only, were used to tune R3b, and `final_b1` was trained on them.
