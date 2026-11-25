# Stage 9 plan: the single test evaluation of all 5 arms (NOT run; waiting for Rimsha's OK)

Written 2026-11-22, before any test access. The test set is still closed:
- `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json`, 68 clips, hash 9c5a1976.
- No `*_test_access.json` file exists, so the test set has never been opened.

## Fixed before the run

**Decision rule.** This was fixed on dev before the run: EfficientGCN (d) is the adopted model (Stages 6–8).
- Its test macro-F1 is the headline number.
- The other 4 arms are reported as comparisons only.
- No model, option, checkpoint, threshold or setting is changed or chosen after the test results are seen.
- Nothing is retrained, and the test set is not evaluated a second time.

**Models.** The frozen final checkpoints are trained on all 328 A2 dev clips, seeds 0 and 1, last epoch:

| Arm | Checkpoints | Input |
|---|---|---|
| efficientgcn | `results/final_a2/final_a2_s{0,1}_last.pt` (SHA-256 in that README) | v2 skeletons, 19 joints, 60-frame windows |
| ctrgcn | `results/final_ctrgcn/final_ctrgcn_s{0,1}_last.pt` | same windows |
| stgcn | `results/final_stgcn/final_stgcn_s{0,1}_last.pt` | same windows |
| original | `results/final_original/final_original_s{0,1}_last.pt` | Ali's relative coords, 33 joints, whole clip 300 → 150 frames |
| vjepa2 | `results/final_vjepa2/final_vjepa2_s{0,1}_last.pt` (probe) + HF encoder `facebook/vjepa2-vitl-fpc64-256` @ `b3c1679b` | RGB video, 2 segments × 16 frames, 3 views, 256 px |

The script refuses to run if any checkpoint SHA-256 differs from the value recorded in its README.

**Options.** These are defined exactly as on dev (Stages 7/8, `scripts/eval_models.py`):
- (a), light: each seed's model on its own; the metric is the mean of the two seeds.
  - Window models: windows every 15 frames, mean of the window logits.
  - original: one whole-clip input.
  - vjepa2: mean of the 3 views' logits.
- (d), adopted: one 2-seed ensemble, logits averaged.
  - Window models: windows at every frame (stride 1) + mirrored input.
  - original: plain + mirrored clip.
  - vjepa2: 3 views + horizontally flipped input.

## Steps

**0. Pre-checks.** These do not open the test set or read any test data.
- `git status`: the code is committed, and the run records the commit hash.
- Test hash = 9c5a1976.
- All 10 final checkpoints match their SHA-256.
- pytest passes.

**1. Dev-cache rebuild check.** This runs first, on dev clips only, and stops on any failure. Each arm's test
input path is run on dev clips and compared with what that arm was trained on.
- **Window models (efficientgcn, ctrgcn, stgcn).** They share one cache, key `b2061fd1bf37`.
  - The test skeletons are read from `data/processed/skeletons_v2`, because `skeletons_v2_dev_v3` holds no
    test clips.
  - Check: rebuild 20 dev clips (2 per class) from `skeletons_v2` with the same `build_clip` and DataConfig.
    The arrays must be **identical** to the training cache.
- **original.** Rebuild the relative coordinates of the same 20 dev clips with `process_video`, from
  `skeletons_v2`, into a scratch folder.
  - They must be **identical** to `data/processed/skeletons_rel_a2`.
  - The `Gym_Reader._load_clip` + `Feeder_Gym` tensors must also be identical.
- **vjepa2.** Run the eval-only feature path the test will use on 10 dev clips (1 per class): frame sampler +
  `EvalVideoTransform` + encoder, plain and flipped.
  - Compare with the cached `s8_vjepa2_feats/eval/<id>.npy`.
  - Pass: max |diff| ≤ 1e-2 (fp16 GPU), **and** the Stage 8 fold-0 seed-0 probe gives identical predictions on
    both versions.
  - A bit-for-bit match is not required, because GPU fp16 kernels may differ in the last bit.
- Reference check: re-score the existing dev predictions with `eval_models.py` and confirm they reproduce the
  dev numbers: EffGCN (d) 0.9351, CTR-GCN (d) 0.933, ST-GCN (d) 0.893, original (d) 0.924, V-JEPA 2 (d)
  0.941.

**2. Open the test set once.**
- `TestSetGuard(split).open(run_id="stage9_final_5arms", purpose="single final test evaluation of the 5 frozen
  arms, approved by Rimsha <date>")`.
- This writes `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram_test_access.json`.
- One process evaluates all 5 arms, because the guard refuses a second opening.
- The clip list comes only from the guard. Labels come from the manifest's `class` column.

**3. Test inputs**, built inside that one process:
- Skeleton windows for the 68 clips, from `skeletons_v2` (the path checked in step 1).
- Relative coordinates for the original arm, written to a new scratch folder. Nothing in `data/` is
  overwritten.
- V-JEPA 2 eval features from the 68 test videos.
  - Videos are matched by file name. 56 have a SHA-256 in the manifest and are checked against it. The other
    12 have none and are checked by a unique file name plus an exact frame-count match against the skeletons
    (as with the 44 dev push_up clips).
  - If a video is missing or does not match, that clip is scored as wrong for vjepa2 and listed; it is not
    dropped.
  - The features stay in `workdir/` and are not committed.

**4. Predict.** One pass per arm and option, using the frozen models only. Save the raw logits
(`test_logits_<arm>.npz`).

**5. Score.** This uses the same code as Stages 7/8. For each arm, (a) and (d):
- macro-F1 with bootstrap 95% CI (2,000 resamples over clips, seed 0), and accuracy;
- per-class F1 and the confusion matrix;
- deadlift false-positive rate for clips, plus windows for the window models;
- number of errors;
- paired bootstrap difference against EfficientGCN under the same option, and of each (a) against EfficientGCN
  (d), with CI;
- the dev estimate beside each test number (dev → test change).

**Breakdown.**
- The test set has **no YouTube clips**: all 68 are from the original dataset, and the manifest's `source`
  column is empty for them. A YouTube-vs-dev breakdown is therefore not possible.
- Instead, accuracy and macro-F1 per **camera view** (manifest `camera_view`: 25 oblique, 22 front/back, 21
  side), for each arm under (d).
- An error-overlap table between the 5 arms under (d).
- Note: with 68 clips, the CIs will be about ±0.05 to ±0.07, and the per-view groups have 21 to 25 clips.

**6. Test-access log.**
- The guard's JSON entry (run id, purpose, time, hash).
- `results/stage_9_test/test_access_log.md`, which records:
  - who approved the run and when, the git commit, and the exact command;
  - the 10 checkpoint SHA-256s verified, and the encoder revision;
  - the start and end time, the pass/fail result of every pre-check, and the SHA-256 of every output file;
  - the statement "no changes after seeing the results".

**7. Write-up.**
- `results/stage_9_test/README.md`: one table of 5 arms × (a)/(d) with dev and test side by side, the
  breakdowns, and the caveats (68 clips, wide CIs, single use).
- A ledger row per arm with `--eval-set test`.
- Commit by file name, no push. Check that the hash is still 9c5a1976, then stop.

## Code to write (after your OK, before the run)

- `scripts/eval_test_final.py`:
  - `--check` runs steps 0–1 only and never opens the test set.
  - `--run --approved-by "<text>"` runs steps 0–5 in one process. The test steps refuse to run unless the dev
    checks pass in the same process.
- An eval-only V-JEPA 2 feature function, shared with `vjepa2_features.py`. The transforms and sampler are not
  changed.
- CPU tests on toy data: the guard is opened exactly once, the dev checks gate the test steps, and option
  (a)/(d) aggregation matches `eval_models.py`.

## Expected cost

About 20 to 30 min on the RTX 3080. Most of it is decoding and transforming the 68 test videos for V-JEPA 2;
the skeleton arms take about 1 min. Peak GPU memory is about 3 GB.

Before the run, I will tell you the command and the time it takes.
