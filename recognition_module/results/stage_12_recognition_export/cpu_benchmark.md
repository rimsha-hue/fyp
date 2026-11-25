# Stage 12: CPU speed check of the recognition pipeline

Date 2026-11-25. Script `scripts/bench_recognition_cpu.py` (numbers in `cpu_benchmark.json`, run logs
`bench_cpu.log`, `bench_cuda0.log`). Dev videos only; no frames or videos are stored.

**Machine:** 11th Gen Intel Core i9-11900H @ 2.50 GHz, 8 physical / 16 logical cores, torch 2.6.0+cu124
(8 threads by default), mediapipe 0.10.35, OpenCV 5.0.0, Python 3.11.9, Windows 11. CPU run with
`CUDA_VISIBLE_DEVICES=-1` and device `cpu` (checked: torch sees no GPU). GPU reference: RTX 3080 Laptop GPU.
Power plan / charger state were not recorded; the two runs below differ by up to 37% on MediaPipe
(85.6 vs 116.9 ms per frame), so treat single numbers as rough (+-30-40%).

**Input:** 5 dev videos (squat_1, barbell biceps curl_45, tricep pushdown_42, lateral raise_5, push-up_53;
2,727 frames), frames resized as the browser sends them (<= 960 px wide, here 960 x 540, JPEG q85).
Model `final_a2:4bd0704b:6aa30435`, option (d). 10 warm-up runs before every measurement. Settings from
`demo_app/config/demo.yaml` (unchanged).

## Results (CPU)

| # | What | n | Median | p90 | Result |
|---|---|---|---|---|---|
| 1 | MediaPipe heavy per frame (JPEG decode + pose), 1 worker | 400 frames | 85.6 ms | 96.5 ms | **11.5 pose fps** |
| 1 | same, 2 workers (per-frame latency rises, throughput up) | 400 frames | 125.1 ms | 146.6 ms | **15.9 pose fps** |
| 2 | Pre-processing per 0.5 s update (3 s buffer: grid, preprocess_clip, last window, idle speed) | 155 updates | 14.8 ms | 23.2 ms | |
| 3 | Model per update, live (d): 2 seeds x (plain + mirror) = 4 forward passes of 1 window | 155 updates | 83.9 ms (8 thr) | 90.1 ms | 67.5 ms with 2 threads |
| 3 | Model per update, light: seed 0, no mirror, 1 forward pass | 155 updates | 20.4 ms (8 thr) | 23.0 ms | 16.2 ms with 2 threads |
| 4 | Whole pipeline, no camera (JPEG -> 2 pose workers -> buffer -> update every 0.5 s -> vote + sets) | 2,727 frames | | | **16.3 fps** (per video 14.8 - 21.5) |
| 4 | One update while the 2 pose workers run (pre-processing + model + vote) | 175 updates | 160.3 ms | 178.9 ms | |
| 5 | Offline, 31.5 s video (chest fly machine_26, 756 frames, native 1280x720) | 1 video | | | **140 s total = 4.5 s per video second**: pose 78.8 s, live replay 7.1 s, clip_option_d 54.3 s (886 windows) |

Model time vs torch threads (part 3, median / p90 ms):

| Threads | live (d) | light |
|---|---|---|
| 8 (default) | 83.9 / 90.1 | 20.4 / 23.0 |
| 1 | 70.1 / 79.4 | 18.0 / 30.0 |
| 2 | 67.5 / 93.4 | 16.2 / 17.1 |
| 4 | 69.7 / 73.6 | 17.2 / 18.8 |

## GPU reference (cuda:0, parts 1-3)

| What | Median | p90 | Note |
|---|---|---|---|
| MediaPipe, 1 worker | 116.9 ms | 168.0 ms | 7.9 pose fps. MediaPipe runs on the **CPU** in both runs (Python package, XNNPACK); the difference to the CPU run is run-to-run variation, not the GPU |
| MediaPipe, 2 workers | 165.5 ms | 196.0 ms | 12.1 pose fps |
| Pre-processing per update | 13.4 ms | 21.3 ms | CPU work in both runs |
| Model live (d), 8 threads | 71.1 ms | 84.0 ms | 56.5 ms with 2 threads |
| Model light | 14.4 ms | 17.6 ms | |

On the GPU one forward pass of one window still takes about 14 ms, so the 4 passes of option (d)
cost about as much as on the CPU. This window size is limited by per-call overhead (many small
kernels, a GPU-to-CPU copy after each pass, the mirror built on the CPU), not by compute.
`recognition_handoff.md` ("a few ms on the RTX 3080") does not hold for the live path as it is now.

## Against the targets

| Target | Measured (CPU) | Verdict |
|---|---|---|
| NFR-PERF-02: >= 15 fps | pose 15.9 fps (2 workers), whole pipeline 16.3 fps; 2 of 5 videos at 14.8 / 14.9 fps; in the GPU run pose was 12.1 fps | **Borderline.** Meets 15 fps on average, not on every video or every run. |
| NFR-PERF-01: 300 ms budget; model + pre-processing "well under" | idle machine: 14.8 + 83.9 = ~99 ms (2 threads: ~82 ms); while pose runs: 160 ms median, 179 ms p90 | **Under 300 ms, but not well under** once MediaPipe shares the CPU. A frame that triggers an update waits for pose (~125 ms) + update (~160 ms) = ~285 ms, close to the budget. Network and phone time are not included. |
| Offline (clip_option_d) | 4.5 s per second of video on CPU | Fine for batch use; not for interactive use on CPU. |

## Notes

- Nothing was changed in the model, the rules or the thresholds. Options that keep the same rule, if
  latency must go down (each needs a parity check before use): `torch.set_num_threads(2)` in the
  service (-20% model time here); run plain + mirror of both seeds as one batch of 2 per seed or 4 in
  one call (fewer calls; float results may differ in the last digits); the "light" setting (1 seed, no
  mirror, ~4x faster) is a different prediction rule and was not evaluated on the test set.
- MediaPipe printed `portable_clearcut_uploader ... Failed to send to clearcut` errors: the library
  tries to send usage telemetry to Google. The uploads failed here, but whether they can succeed
  matters for the privacy requirement (NFR-PRIV-01). **To confirm** (Mudassir: Python service).
- Part 4 has no camera pacing: frames are available at once, so the pipeline runs as fast as the
  CPU allows. With a 30 fps camera the service drops frames beyond `max_in_flight` (2).
