# Second-labeller subset (inter-rater agreement)

50 items (33 from sheet A, 17 from sheet B; seed 0), re-drawn exactly as on the original sheets and renumbered
K001-K050. Made by `scripts/make_kappa_subset.py`; scored by `scripts/eval_kappa.py` (Cohen's kappa).

## For the second labeller

Work alone. **Do not open** `../A_labels.csv`, `../B_labels.csv`, `../A_key.csv`, `../B_key.csv` or `K_key.csv`.

1. Open the images `K_pages/page_01.jpg` to `page_05.jpg`. Each tile shows its id and its question in the black bar.
2. Open `K_labels.csv` (Excel or any editor). For every row type one value in `label`; `note` is optional.
   In Excel save as **"CSV UTF-8 (Comma delimited)"**.

### Tiles marked `[A]`: is the drawn skeleton correct? (green lines, red dots)

| label | meaning |
|---|---|
| `C` | correct: every drawn joint is on the right body part of the person exercising (small offsets are fine) |
| `P` | partly wrong: right person, but at least one limb is clearly in the wrong place |
| `W` | wrong: tangled/garbage, on an object/photo/logo, or on another person (bystander, spotter) |
| `U` | cannot tell (too dark, blurred, hidden); use rarely, do not guess |

Judge only the drawn joints (missing legs = masked on purpose; judge the upper body). The face is never drawn.

### Tiles marked `[B]`: which numbered pose is on the person doing the exercise?

Pose 1 is **green**, pose 2 is **magenta** (the number is drawn near the head; if the head is outside the image,
use the colour).

| label | meaning |
|---|---|
| `1` / `2` | that pose is on the person exercising |
| `0` | neither pose is on the person exercising |
| `U` | cannot tell who is exercising (e.g. two people demonstrating) |

Choose by person, not by skeleton quality. If both poses are on the person exercising, write the better-fitting one
(if equal, `1`) and put `dup` in `note`.

## After labelling

`python scripts/eval_kappa.py --dir results/stage_3_gate_check` writes `kappa/kappa_results.json`: raw agreement and
Cohen's kappa with bootstrap 95% CIs for sheet A (C/P/W and bad-vs-correct) and sheet B (pose choice).
With 33 and 17 items the CIs will be wide; the result is reported as a reliability check, not a precise estimate.
