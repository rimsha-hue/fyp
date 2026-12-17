# Stage 18: live fixes

Rules fixed beforehand: [PLAN.md](PLAN.md). Tune = people of folds 0-2, check = people of folds 3-4.

## A. Recognition check (`src/inference/motion_check.py`): PASS on the check part, one run

| | model only | with the check |
|---|---|---|
| sets that open on the right exercise | 155 of 186 | 156 of 186 |
| sets that open on a wrong exercise | 7 | 6 |
| stable predictions that mix up squat and deadlift | 1 | 0 |
| shoulder press called pull_up (8 clips) | 7 | 1 |
| lat pulldown called pull_up | 18 | 5 |
| real pull-ups found | 9 | 9 |

**Not solved:** on the tune part 30 stable squat / deadlift mix-ups stay. They come from 4 clips in which the shape really is
ambiguous: air squats bent far over with hanging arms, a lifter picking the bar up before squatting, an upright deadlift filmed
from the front. With a selected exercise they no longer matter (see B); in auto-detect they can still happen.

## B. Rep counter (`src/live/cycle_counter.py`, settings `cycles.yaml`)

**Version 1 (commit e264246): FAIL.** Mean error per set on the check part 1.05 (R3b 0.99). The counting itself was good (0.63), but
the limits on the shape of a rep refused real reps of new people, most of all tricep dips (0.0 without the limits, 3.0 with them).

**Version 2,** made after seeing that result: the shape only decides when the recognition model is not sure. Because the check
part had been seen once, its score is weaker evidence than a first run.
