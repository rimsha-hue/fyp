# E0: review of the 26 misclassified validation clips (baseline, last epoch)

`scripts/error_review.py` (CPU; validation predictions of the 5 folds; the test set is not read).
`errors.csv` has one row per wrong clip: fold, clip, true/pred class, subject, camera_view (automatic hint),
% no-pose frames, % gate-rejected (of detected, current gate with pose[0]), % frames with hips off-screen,
median shoulder width (fraction of image width; large = close-up, near 0 = pure side view), % multi-person
frames, manifest flags, how many val clips of that subject/class the fold had and how many were wrong, and the
true class's train clips/subjects in that fold. Overlay sheets (`sheets/`, local, not committed): 8 frames of
the wrong clip with the pose[0] skeleton (green = accepted by the gate, orange = rejected, "no pose") and 4
frames of a correctly classified val clip of the predicted class. All 26 sheets were looked at (13 one by one; 7
are siblings of a checked clip - same subject and source).

No clip is split-screen; none of the 26 has a known-issue flag; one (curl_54) is flagged multi_person.
**Note:** the automatic camera_view hint calls back views `front_or_back`; several errors are back views.

## Error groups and likely causes

| group | clips (fold, subject) | n | skeleton | likely cause |
|---|---|---|---|---|
| **1a. curl <-> pushdown, back view** | curl_54/57/60 (f3, A016) -> pushdown; pushdown_4/5 (f2, A231) -> curl; pushdown_32/33 (f1, A241; tight crop) -> curl | 7 | **wrong**: forearms hidden behind the torso, arm joints tangled or jumping | self-occlusion from behind; the moving joints (elbow, wrist) are exactly the ones that are wrong |
| 1b. curl -> pushdown, bar crosses body | curl_43 (f2, A011, oblique-front) | 1 | partly wrong when the bar passes the torso | occlusion by the bar/plates |
| 1c. curl <-> pushdown, correct skeleton | pushdown_34/35 (f0, A242, front), pushdown_10 (f4, A233, pure side), pushdown_44 (f4, A096, front, moving camera) | 4 | correct | genuinely similar arm path (elbow fixed at the side, forearm arc); the skeleton has no hand/grip and no bar vs rope |
| **2a. squat -> chest fly** | squat_17/18/19 (f1, **A210**) | 3 | **correct** | bodyweight "air squat" at home, shallow, arms swing forward / to the chest each rep (an Indonesian tutorial); the training squats are loaded (barbell / Smith) with fixed arms, so the arm motion dominates. A variant missing from training, not a skeleton problem |
| 2b. squat -> leg raises | squat_1/6 (f0, A208) | 2 | correct, legs partly cut at the bottom | Smith-machine squat with hands up on the bar, upright body: same upper-body posture as a hanging leg raise; leg motion partly out of frame |
| 2c. squat -> pushdown | squat_12 (f4, A189, oblique) | 1 | correct but scale jumps | hand-held camera zooms from full body to legs-only close-ups |
| **3. unusable clip (close-up)** | curl_58 (f1, A020, back of shoulders, 47% no pose), curl_41 (f4, A009, arms only, 60% no pose) | 2 | **no body / garbage** | no whole-body skeleton exists; both pass the validity rule (<= 70% no-pose) |
| 4. unusual view / variant | lateral_raise_16 (f2, A006, pure side) -> pushdown; curl_61 (f2, A006, pure side) -> squat; lateral_raise_21 (f4, A133, **seated**) -> squat; push-up_18 (f1, A174, camera above the head looking down the back) -> lateral raise; tricep_dips_7 (f2, A225, front, looking down) -> push-up; chest_fly_1 (f4, A060, front) -> squat | 6 | correct | views or variants rare in training (pure side view with the far arm hidden; seated lateral raise; top-down push-up); chest_fly_1 has no visible cause |

Summary: **10 of 26 errors (38%) have wrong or missing skeletons** (1a, 1b, 3: back views and close-ups);
**16 have correct skeletons** and are view/variant gaps (2a, 2b, 2c, 4) or genuinely similar motion (1c).

A210 specifically: the skeletons are correct in all checked frames, the person is the exerciser (no
bystander), and the label is right. The model has not seen an arms-moving bodyweight squat.

## What this means for the planned changes

- **H (hands, V = 25)** can only help 1c (4 clips): in back views (1a) the hands are hidden too.
- **A3 (rotation / scale)** targets group 4 and 2c (side / top-down views, zoom).
- **A2 (joint noise / dropout)** may make the model less sensitive to the tangled arms in 1a/1b, but cannot
  recover the motion.
- **Gap interpolation** does not address these errors (only the two close-ups have many missing frames).
- Data-side options (not done, need a decision): (i) a camera_view label that separates back from front (by
  hand, or from the face landmarks' visibility); (ii) a validity rule for close-ups (e.g. hips off-screen in
  > 80% of frames AND > 40% no-pose) - it would remove curl_41 and curl_58; (iii) the 2a/4 variants are
  real-world variety a gym app must handle - more varied training clips, not a model fix.
