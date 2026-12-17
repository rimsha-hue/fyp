# Stage 18: live fixes (exercise mix-ups, false reps, form rules for all 10 exercises). PLAN AND RULES

Written 2026-12-17, before any fix was scored. Branch `form-rules-all-exercises`. No training. No frozen file changes
(`src/live/counters*.py`, `periodicity.py`, `set_tracker.py`, the B1 weights).

**Never used:** locked test v2, the spent Stage 9 test clips, Fit3D s08-s11.

## Reported problems

1. Deadlift and squat are mixed up; overhead press is called pull-up.
2. Reps are counted while standing still, while walking up to the camera, and while not doing the selected exercise.
3. Other wrong rep counts.
4. Form rules exist for 3 of the 10 exercises only.

## Data split (people never in both parts)

- **Tune:** dev people of B1 folds 0, 1, 2. **Check:** folds 3, 4, scored once after the settings are committed.
- Recognition on dev clips always uses the B1 models of the clip's own fold (`s8_B1_s0/s1_f*`), which never saw that person.
- Out-of-class clips (shoulder press, lat pulldown and others of the original 22 classes) were never trained on. They are split
  by clip number: odd = tune, even = check.

## Seen before writing

- Whole-clip medians of movement features for ALL dev folds and out-of-class clips, per class (trunk lean, joint ranges, how far
  hands and shoulders travel in the picture). The ideas below come from that table, so the check part is not fully blind to them.
- View labels against two view estimates, all folds: the current rule (shoulder width in the picture) finds 75 of 110 side clips,
  the shoulder-line angle of Stage 17 finds 97 of 110.
- The 31 saved live run logs (counts and labels only), and the published R3b results on all 245 sets.
- `R3B_GATE_RULE.md` says there is no third guard version on these sets. This is not another guard on R3b but a different
  counter. It still looks at the same sets again, so a pass here is weaker evidence than a new recording.

## A. Recognition check

A rule layer after the model, using what the hip-centred model input cannot see. It may only (a) turn a label into "not sure" or
(b) swap squat and deadlift. It is kept only if, on the check part:

1. no class loses more than 1 clip in "label the set opens on" accuracy, and the total does not fall;
2. squat/deadlift mix-ups do not increase;
3. shoulder-press clips that open as pull_up fall by at least half.

## B. Rep counter

New counter: the exercise's own joint signal must complete a full there-and-back cycle of at least a per-exercise size. It
replaces R3b as the displayed count only if, on the check part (hand-counted primary sets, exercise given):

1. mean absolute error per set is not above R3b's on the same sets;
2. clips of OTHER exercises, scored as the selected exercise, give fewer counted reps than R3b;
3. still people (plank clips, and frozen poses with real MediaPipe jitter) give at most 1 rep per 30 s.

Otherwise R3b stays the count and the new counter is reported as tried.

## C. Form rules

The 26 checks of `stage_17_form/PLAN.md` section 3 plus the checks Mudassir added (BC4, PU3, SQ4, SQ5). Views by shoulder-line
angle. Thresholds marked S or G start from the plan; D thresholds are the value that 95 % of tune reps stay inside, every person
weighted equally, at least 10 people. An S or G threshold failing more than 10 % of tune reps moves once to that 95 % value, only
towards fewer alarms. On the check part, a check that flags more than 10 % of reps, or is assessable for fewer than 8 people, is
**logged only**: shown in the report, never spoken as a cue and never makes a rep invalid.

**Nobody has judged these clips for form.** So this measures how often a check complains about ordinary web reps. It does not
measure how many real faults it catches. All thresholds stay provisional until a coach reads them and deliberate faults are filmed.
