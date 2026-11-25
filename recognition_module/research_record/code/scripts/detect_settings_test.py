"""Stage 0b: compare MediaPipe Pose Landmarker settings on hard videos.

Settings = model {full, heavy} x running mode {IMAGE, VIDEO} x confidence
{0.5, 0.3, 0.1} (all three MediaPipe confidences set to the same value).
num_poses=2 and pose[0] is kept, exactly like extract_frame_skeletons.py (v1).

  run:     python scripts/detect_settings_test.py run [--videos ...] [--configs ...]
  analyse: python scripts/detect_settings_test.py analyse

Raw landmarks go to results/detect_test/raw/<config>.npz (git-ignored); tables
(UTF-8 CSV/JSON) and overlays go to results/detect_test/.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
FRAMES = REPO / "data/processed/frames"
SKEL_V1 = REPO / "data/processed/skeletons"
OUT = REPO / "results/detect_test"
RAW = OUT / "raw"
MODELS = {"full": REPO / "models/pose_landmarker_full.task",
          "heavy": REPO / "models/pose_landmarker_heavy.task"}

WORST = ["leg_extension/leg extension_14", "lat_pulldown/lat pulldown_6",
         "decline_bench_press/dbp_1", "decline_bench_press/dbp_5",
         "bench_press/bench press_55", "tricep_pushdown/tricep pushdown_33",
         "lat_pulldown/lat pulldown_25", "bench_press/bench press_16",
         "leg_extension/leg extension_22",
         "barbell_biceps_curl/barbell biceps curl_20"]
CONTROL = ["lateral_raise/lateral raise_12", "squat/squat_13",
           "bench_press/bench press_15"]
REFERENCE = "full_IMAGE_0.5"  # == v1 extraction setting
START, MAX_FRAMES = 0, None  # contiguous window per video (None = to the end)

# MediaPipe landmark indices
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
BONES = [(L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
         (L_HIP, L_KN), (L_KN, L_AN), (R_HIP, R_KN), (R_KN, R_AN),
         (L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP)]
CONN = BONES + [(L_AN, 31), (R_AN, 32), (L_WR, 19), (R_WR, 20), (0, L_SH),
                (0, R_SH)]


def all_configs():
    return [f"{m}_{mode}_{c}" for m in ("full", "heavy")
            for mode in ("IMAGE", "VIDEO") for c in ("0.5", "0.3", "0.1")]


def parse(cfg):
    m, mode, c = cfg.split("_")
    return m, mode, float(c)


def key(name):
    return name.replace("/", "__")


def video_fps():
    fps = {}
    with open(REPO / "data/metadata/video_metadata.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                fps[f"{r['exercise']}/{r['video_name']}"] = float(r["effective_fps"])
            except ValueError:
                pass
    return fps


def make_landmarker(model, mode, conf, num_poses=2):
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    rm = vision.RunningMode.IMAGE if mode == "IMAGE" else vision.RunningMode.VIDEO
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODELS[model])),
        running_mode=rm, num_poses=num_poses,
        min_pose_detection_confidence=conf, min_pose_presence_confidence=conf,
        min_tracking_confidence=conf))


def run_config(job):
    cfg, videos, raw, start, max_frames = job
    import mediapipe as mp
    model, mode, conf = parse(cfg)
    fps = video_fps()
    arrays, t0, nframes = {}, time.time(), 0
    for name in videos:
        files = sorted((FRAMES / name).glob("frame_*.jpg"))
        files = files[start:start + max_frames if max_frames else None]
        T = len(files)
        img = np.zeros((T, 2, 33, 4), np.float32)    # x, y, z, visibility
        world = np.zeros((T, 2, 33, 3), np.float32)
        npose = np.zeros(T, np.int8)
        step_ms = 1000.0 / fps.get(name, 30.0)
        with make_landmarker(model, mode, conf) as lm:  # fresh per video
            for i, f in enumerate(files):
                bgr = cv2.imread(str(f))
                if bgr is None:
                    continue
                im = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                r = (lm.detect(im) if mode == "IMAGE"
                     else lm.detect_for_video(im, int(round(i * step_ms))))
                npose[i] = len(r.pose_landmarks)
                for p, pts in enumerate(r.pose_landmarks[:2]):
                    img[i, p] = [[q.x, q.y, q.z, q.visibility] for q in pts]
                for p, pts in enumerate(r.pose_world_landmarks[:2]):
                    world[i, p] = [[q.x, q.y, q.z] for q in pts]
        nframes += T
        k = key(name)
        arrays[f"{k}__img"], arrays[f"{k}__world"] = img, world
        arrays[f"{k}__npose"] = npose
    raw.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw / f"{cfg}.npz", **arrays)
    dt = time.time() - t0
    return cfg, nframes, dt


# ---------------------------------------------------------------- analysis
def load(cfg):
    return np.load(RAW / f"{cfg}.npz")


def v1_arrays(name):
    """v1 JSON pose[0]: detected mask (T,) and image x/y (T,33,2)."""
    import sys
    sys.path.insert(0, str(REPO / "src/pipeline"))
    from extract_frame_skeletons import LANDMARK_NAMES
    files = sorted((SKEL_V1 / name).glob("frame_*.json"))
    files = files[START:START + MAX_FRAMES if MAX_FRAMES else None]
    xy = np.zeros((len(files), 33, 2), np.float32)
    det = np.zeros(len(files), bool)
    for i, f in enumerate(files):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("has_pose"):
            det[i] = True
            xy[i] = [[d["joints"][n]["x"], d["joints"][n]["y"]]
                     for n in LANDMARK_NAMES]
    return det, xy


def torso_len_img(xy):
    sh = (xy[..., L_SH, :] + xy[..., R_SH, :]) / 2
    hp = (xy[..., L_HIP, :] + xy[..., R_HIP, :]) / 2
    return np.linalg.norm(sh - hp, axis=-1)


def bone_cv(world, det):
    """median over bones of the coefficient of variation of bone length."""
    w = world[det, 0]
    if len(w) < 3:
        return float("nan")
    cvs = []
    for a, b in BONES:
        L = np.linalg.norm(w[:, a] - w[:, b], axis=-1)
        cvs.append(L.std() / max(L.mean(), 1e-6))
    return float(np.median(cvs))


def jitter(xy, det):
    """median frame-to-frame displacement of body joints over consecutive
    detected frames, in units of image torso length."""
    idx = np.where(det)[0]
    if len(idx) < 3:
        return float("nan")
    pairs = idx[:-1][np.diff(idx) == 1]
    if len(pairs) == 0:
        return float("nan")
    body = list(range(11, 29))
    d = np.linalg.norm(xy[pairs + 1][:, body] - xy[pairs][:, body], axis=-1).mean(1)
    t = np.maximum(torso_len_img(xy[pairs]), 1e-3)
    return float(np.median(d / t))


def pose_dist(a, b):
    """mean body-joint distance between two (N,33,2) poses / torso length."""
    body = list(range(11, 29))
    d = np.linalg.norm(a[:, body] - b[:, body], axis=-1).mean(1)
    return d / np.maximum((torso_len_img(a) + torso_len_img(b)) / 2, 1e-3)


def draw(img, xy, color, vis=None):
    h, w = img.shape[:2]
    P = [(int(x * w), int(y * h)) for x, y in xy]
    for a, b in CONN:
        cv2.line(img, P[a], P[b], color, 2)
    for i in range(11, 33):
        cv2.circle(img, P[i], 3, (0, 0, 255), -1)


def overlay_sheet(name, frames_idx, cfgs, data, path):
    files = sorted((FRAMES / name).glob("frame_*.jpg"))
    rows = []
    for i in frames_idx:
        tiles = []
        for cfg in cfgs:
            im = cv2.imread(str(files[i]))
            scale = 320 / im.shape[1]
            im = cv2.resize(im, None, fx=scale, fy=scale)
            img = data[cfg][f"{key(name)}__img"]
            n = int(data[cfg][f"{key(name)}__npose"][i])
            if n >= 2:
                draw(im, img[i, 1, :, :2], (255, 128, 0))   # second pose: blue
            if n >= 1:
                draw(im, img[i, 0, :, :2], (0, 255, 0))     # kept pose: green
            label = f"{cfg} f{i} n={n}"
            cv2.rectangle(im, (0, 0), (im.shape[1], 18), (0, 0, 0), -1)
            cv2.putText(im, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1)
            tiles.append(im)
        rows.append(np.hstack(tiles))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(str(path), np.vstack(rows))


def stable_mask(det, xy, thr=0.25):
    """detected frames whose pose is within thr torso lengths of the pose in
    an adjacent detected frame (real poses move smoothly; garbage jumps)."""
    T = len(det)
    ok = np.zeros(T, bool)
    for s in (1, -1):
        a = np.arange(T)
        b = a + s
        m = (b >= 0) & (b < T)
        a, b = a[m], b[m]
        both = det[a] & det[b]
        dist = np.full(len(a), np.inf)
        dist[both] = pose_dist(xy[a[both]], xy[b[both]])
        ok[a[dist < thr]] = True
    return ok


def analyse(videos, cfgs):
    test_set = [v for v in videos if v not in CONTROL]
    data = {c: load(c) for c in cfgs if (RAW / f"{c}.npz").exists()}
    cfgs = [c for c in cfgs if c in data]
    det = {c: {v: data[c][f"{key(v)}__npose"] > 0 for v in videos} for c in cfgs}
    xy = {c: {v: data[c][f"{key(v)}__img"][:, 0, :, :2] for v in videos} for c in cfgs}

    # 1. detected-frame counts
    with open(OUT / "detect_counts.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "frames", "v1"] + cfgs)
        tot = {c: 0 for c in cfgs}
        tot_v1, tot_T = 0, 0
        for v in videos:
            d1, _ = v1_arrays(v)
            T = len(d1)
            w.writerow([v, T, int(d1.sum())] + [int(det[c][v].sum()) for c in cfgs])
            if v in test_set:
                tot_T += T
                tot_v1 += int(d1.sum())
                for c in cfgs:
                    tot[c] += int(det[c][v].sum())
        w.writerow(["TOTAL_TEST", tot_T, tot_v1] + [tot[c] for c in cfgs])

    report = {}
    # 2. parity of the harness with v1 (reference setting)
    if REFERENCE in cfgs:
        par = {}
        for v in videos:
            d1, xy1 = v1_arrays(v)
            dr = det[REFERENCE][v]
            both = d1 & dr
            par[v] = {"det_disagree": int((d1 != dr).sum()),
                      "max_abs_xy_diff": float(np.abs(xy1[both] - xy[REFERENCE][v][both]).max())
                      if both.any() else None}
        report["harness_vs_v1"] = par

    # 3. lower thresholds: only add detections? joints unchanged?
    mono = {}
    for m in ("full", "heavy"):
        for mode in ("IMAGE", "VIDEO"):
            ref = f"{m}_{mode}_0.5"
            for c in ("0.3", "0.1"):
                low = f"{m}_{mode}_{c}"
                if ref not in cfgs or low not in cfgs:
                    continue
                lost = added = n_both = n_changed = 0
                maxdiff = 0.0
                for v in videos:
                    a, b = det[ref][v], det[low][v]
                    lost += int((a & ~b).sum())
                    added += int((b & ~a).sum())
                    both = a & b
                    n_both += int(both.sum())
                    if both.any():
                        diff = np.abs(xy[ref][v][both] - xy[low][v][both]).max(axis=(1, 2))
                        n_changed += int((diff > 1e-4).sum())
                        maxdiff = max(maxdiff, float(diff.max()))
                mono[f"{low} vs {ref}"] = {
                    "lost": lost, "added": added, "both": n_both,
                    "both_changed_gt_1e-4": n_changed, "max_abs_xy_diff": maxdiff}
    report["lower_threshold_vs_0.5"] = mono

    # 4. quality proxies per setting (pooled over the worst 10 / controls)
    qual = {}
    for c in cfgs:
        for group, vids in (("test", test_set), ("control", CONTROL)):
            vids = [v for v in vids if v in videos]
            bcv = [bone_cv(data[c][f"{key(v)}__world"], det[c][v]) for v in vids]
            jit = [jitter(xy[c][v], det[c][v]) for v in vids]
            vis = np.concatenate([data[c][f"{key(v)}__img"][det[c][v], 0, 11:29, 3].ravel()
                                  for v in vids] or [np.zeros(0)])
            multi = int(sum((data[c][f"{key(v)}__npose"] >= 2).sum() for v in vids))
            stab = int(sum(stable_mask(det[c][v], xy[c][v]).sum() for v in vids))
            qual[f"{c}|{group}"] = {
                "detected": int(sum(det[c][v].sum() for v in vids)),
                "stable_detected": stab,
                "frames": int(sum(len(det[c][v]) for v in vids)),
                "median_bone_len_cv": float(np.nanmedian(bcv)) if vids else None,
                "median_jitter_torso": float(np.nanmedian(jit)) if vids else None,
                "mean_visibility_body": float(vis.mean()) if vis.size else None,
                "multi_person_frames": multi}
    report["quality"] = qual

    # 5. cross-model agreement (full vs heavy, same mode/conf) on frames both
    #    detect; split into frames the reference also detects ("old") vs not ("new")
    agree = {}
    for mode in ("IMAGE", "VIDEO"):
        for cf in ("0.5", "0.3", "0.1"):
            a, b = f"full_{mode}_{cf}", f"heavy_{mode}_{cf}"
            if a not in cfgs or b not in cfgs or REFERENCE not in cfgs:
                continue
            old, new = [], []
            for v in videos:
                both = det[a][v] & det[b][v]
                d = pose_dist(xy[a][v][both], xy[b][v][both])
                r = det[REFERENCE][v][both]
                old.append(d[r])
                new.append(d[~r])
            old, new = np.concatenate(old), np.concatenate(new)
            agree[f"{mode}_{cf}"] = {
                "n_old": int(old.size), "median_dist_old": float(np.median(old)) if old.size else None,
                "frac_old_lt_0.2": float((old < 0.2).mean()) if old.size else None,
                "n_new": int(new.size), "median_dist_new": float(np.median(new)) if new.size else None,
                "frac_new_lt_0.2": float((new < 0.2).mean()) if new.size else None}
    report["full_vs_heavy_agreement"] = agree

    (OUT / "detect_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                            encoding="utf-8")

    # 6. overlays: frames missed by the reference but found by a low setting
    sheet_cfgs = [c for c in (REFERENCE, "full_IMAGE_0.1", "full_VIDEO_0.1",
                              "heavy_IMAGE_0.1", "heavy_VIDEO_0.1",
                              "heavy_VIDEO_0.5") if c in cfgs]
    for v in videos:
        any_low = np.zeros_like(det[sheet_cfgs[0]][v])
        for c in sheet_cfgs[1:]:
            any_low |= det[c][v]
        cand = np.where(any_low & ~det[REFERENCE][v])[0]
        if len(cand) == 0:
            cand = np.where(det[REFERENCE][v])[0]
        picks = cand[np.linspace(0, len(cand) - 1, min(3, len(cand))).astype(int)]
        overlay_sheet(v, picks, sheet_cfgs, data,
                      OUT / f"sheet_{key(v).replace(' ', '_')}.jpg")
    print(json.dumps({k: report[k] for k in report if k != "quality"}, indent=1))


def bbox_area(xy):
    body = xy[..., 11:29, :]
    span = body.max(axis=-2) - body.min(axis=-2)
    return span[..., 0] * span[..., 1]


def hip_centre(xy):
    return (xy[..., L_HIP, :] + xy[..., R_HIP, :]) / 2


def multi_person(videos, cfgs):
    """Which pose is kept (pose[0]) when two are detected?"""
    rows = []
    for c in cfgs:
        if not (RAW / f"{c}.npz").exists():
            continue
        z = load(c)
        for v in videos:
            k = key(v)
            n = z[f"{k}__npose"]
            p0 = z[f"{k}__img"][:, 0, :, :2]
            p1 = z[f"{k}__img"][:, 1, :, :2]
            multi = np.where(n >= 2)[0]
            dup = pose_dist(p0[multi], p1[multi]) < 0.3
            larger0 = bbox_area(p0[multi]) >= bbox_area(p1[multi])
            # identity switch: previous frame's kept pose is closer to pose[1]
            prev = multi[(multi > 0) & (n[np.maximum(multi - 1, 0)] >= 1)]
            d0 = pose_dist(p0[prev - 1], p0[prev])
            d1 = pose_dist(p0[prev - 1], p1[prev])
            switch = (d1 < d0) & (pose_dist(p0[prev], p1[prev]) >= 0.3)
            det = n >= 1
            pairs = np.where(det[:-1] & det[1:])[0]
            jump = np.linalg.norm(hip_centre(p0[pairs + 1]) - hip_centre(p0[pairs]),
                                  axis=-1) > 0.15
            jump_idx = pairs[jump] + 1
            rows.append({
                "config": c, "video": v, "frames": len(n), "detected": int(det.sum()),
                "multi_frames": int(len(multi)),
                "multi_duplicates_same_body": int(dup.sum()),
                "multi_distinct": int((~dup).sum()),
                "distinct_pose0_is_larger": int((larger0 & ~dup).sum()),
                "identity_switches": int(switch.sum()),
                "hip_jumps_gt_0.15": int(jump.sum()),
                "hip_jumps_in_multi_frames": int(np.isin(jump_idx, multi).sum()),
            })
    with open(OUT / "multi_person.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "multi"])
    ap.add_argument("--videos", nargs="*", default=WORST + CONTROL)
    ap.add_argument("--configs", nargs="*", default=all_configs())
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--tag", default="", help="sub-folder for raw output and tables")
    ap.add_argument("--max_frames", type=int, default=None,
                    help="use only the first N (contiguous) frames per video")
    ap.add_argument("--start_frame", type=int, default=0,
                    help="first frame index of the window")
    ap.add_argument("--videos_file", help="text file, one class/video per line")
    args = ap.parse_args()
    global RAW, OUT, START, MAX_FRAMES
    if args.tag:
        RAW, OUT = RAW / args.tag, OUT / args.tag
    START, MAX_FRAMES = args.start_frame, args.max_frames
    if args.videos_file:
        args.videos = [l.strip() for l in open(args.videos_file, encoding="utf-8")
                       if l.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "run":
        jobs = [(c, args.videos, RAW, args.start_frame, args.max_frames)
                for c in args.configs]
        with Pool(min(args.procs, len(jobs))) as pool:
            for cfg, n, dt in pool.imap_unordered(run_config, jobs):
                print(f"{cfg}: {n} frames in {dt:.0f}s ({1000 * dt / n:.1f} ms/frame)",
                      flush=True)
    elif args.cmd == "multi":
        multi_person(args.videos, args.configs)
    else:
        analyse(args.videos, args.configs)


if __name__ == "__main__":
    main()
