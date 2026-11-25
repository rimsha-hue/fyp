"""Step 3b: cut the new videos to their exercise part from pose motion, and turn them
into clips (CPU; skeletons_v2_new, pose[0]).

Rule (fixed before looking at results, Rimsha 2026-11-11 "trim talking intros / end
cards; videos over 60 s: max 3 clips per person, same subject ID"):
  speed(t)  = median over key joints (shoulders, elbows, wrists, hips, knees, ankles) of
              the image displacement to the previous frame, x fps, / median torso length
              of the video (frames without a pose: 0)
  smoothed  = 1-second moving average
  active    = pose present AND smoothed > max(--rel x 90th percentile, --floor)
  segments  = active runs merged across gaps <= --merge-gap s, kept if >= --min-len s
  full-body = (only for --full-body ids, e.g. N007) hips, knees, ankles and shoulders all
              inside the image; segments are then computed on active AND full-body, with
              --full-body-merge-gap (0.5 s) so close-ups split the segments
  clips     = the segments; a segment > --max-clip s is split into equal parts; at most
              --max-clips clips per video (the longest kept), all with the video's subject
Clip skeletons are copied (renumbered from frame_000000.json) into
data/processed/skeletons_v2_new_clips/<class>/<clip>/; frames are NOT copied (their
source frame range is in the clip table). Outputs: data/metadata/new_clips.csv,
results/stage_4_new_data/segments.csv and motion plots (local).

  python scripts/new_data_segments.py

Instagram batch (2026-11-20): same rule, unchanged; the motion cut is the fallback only
(clips with a trim time in the verdict report get a reviewed cut in new_data_recut.py):
  python scripts/new_data_segments.py --resolved data/metadata/new_videos_resolved_ig.csv \
      --meta data/metadata/video_metadata_new_v3.csv --skeletons data/processed/skeletons_v2_new_v3 \
      --frames data/processed/frames_new_v3 \
      --clips-root data/processed/skeletons_v2_new_v3_motion --out data/metadata/new_clips_v3_motion.csv \
      --report results/stage_4_new_data_v3/segments.csv --plots results/stage_4_new_data_v3/motion_plots \
      --full-body
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip  # noqa: E402

KEY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
FULL = [11, 12, 23, 24, 25, 26, 27, 28]


def runs(mask):
    """[(start, end_exclusive)] of True runs"""
    out, s = [], None
    for i, v in enumerate(np.append(mask, False)):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i))
            s = None
    return out


def motion(g, fps):
    p, img = g["present"], g["img"]
    T = len(p)
    torso = np.linalg.norm((img[:, 11] + img[:, 12]) / 2 - (img[:, 23] + img[:, 24]) / 2, axis=-1)
    scale = float(np.nanmedian(torso[p])) if p.any() else 1.0
    sp = np.zeros(T)
    both = p[1:] & p[:-1]
    d = np.linalg.norm(img[1:, KEY] - img[:-1, KEY], axis=-1)
    sp[1:][both] = np.median(d[both], axis=1) * fps / max(scale, 1e-6)
    k = max(int(round(fps)), 1)
    sm = np.convolve(sp, np.ones(k) / k, mode="same")
    return sp, sm


def segments(active, fps, merge_gap, min_len):
    rs = runs(active)
    merged = []
    for s, e in rs:
        if merged and (s - merged[-1][1]) / fps <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if (e - s) / fps >= min_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolved", default="data/metadata/new_videos_resolved.csv")
    ap.add_argument("--meta", default="data/metadata/video_metadata_new.csv")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2_new")
    ap.add_argument("--frames", default="data/processed/frames_new",
                    help="frames root written to the clips table (frames_dir)")
    ap.add_argument("--clips-root", default="data/processed/skeletons_v2_new_clips")
    ap.add_argument("--out", default="data/metadata/new_clips.csv")
    ap.add_argument("--report", default="results/stage_4_new_data/segments.csv")
    ap.add_argument("--plots", default="results/stage_4_new_data/motion_plots")
    ap.add_argument("--rel", type=float, default=0.25)
    ap.add_argument("--floor", type=float, default=0.15, help="torso lengths per second")
    ap.add_argument("--merge-gap", type=float, default=5.0)
    ap.add_argument("--min-len", type=float, default=3.0)
    ap.add_argument("--max-clip", type=float, default=60.0)
    ap.add_argument("--max-clips", type=int, default=3)
    ap.add_argument("--full-body", nargs="*", default=["N007"])
    ap.add_argument("--full-body-merge-gap", type=float, default=0.5)
    ap.add_argument("--force", action="store_true", help="rebuild the clip folders")
    a = ap.parse_args()
    res = pd.read_csv(REPO / a.resolved).fillna("")
    res = res[res["include"].astype(str) == "True"]
    meta = pd.read_csv(REPO / a.meta)
    meta["file"] = meta["source_file"]
    res = res.merge(meta[["file", "exercise", "video_name", "effective_fps", "first_frame",
                          "extracted_frame_count"]], on="file", how="left")
    croot = REPO / a.clips_root
    if croot.exists() and any(croot.rglob("*.json")):
        if not a.force:
            sys.exit(f"{croot} already has clips; use --force to rebuild")
        shutil.rmtree(croot)
    cfg = QualityConfig()
    rep, clips, plots = [], [], []
    for r in res.itertuples():
        fps = float(r.effective_fps)
        vd = REPO / a.skeletons / r.exercise / r.video_name
        g = gate_clip(vd, cfg, selection="pose0")
        sp, sm = motion(g, fps)
        p = g["present"]
        thr = max(a.rel * float(np.percentile(sm[p], 90)) if p.any() else np.inf, a.floor)
        active = p & (sm > thr)
        if r.id in a.full_body:
            x = g["img"][:, FULL]
            inside = ((x >= 0) & (x <= 1)).all(axis=(1, 2))
            active &= inside
        segs = segments(active, fps, a.full_body_merge_gap if r.id in a.full_body
                        else a.merge_gap, a.min_len)
        # split long segments, keep at most max_clips (longest), in time order
        parts = []
        for s, e in segs:
            n = max(1, math.ceil((e - s) / fps / a.max_clip))
            b = np.linspace(s, e, n + 1).round().astype(int)
            parts += [(int(b[i]), int(b[i + 1])) for i in range(n)]
        kept = sorted(sorted(parts, key=lambda t: t[1] - t[0], reverse=True)[:a.max_clips])
        off = int(r.first_frame)
        rep.append({"id": r.id, "video": f"{r.exercise}/{r.video_name}", "fps": fps,
                    "used_s": round(len(p) / fps, 1), "pose_pct": round(100 * p.mean(), 1),
                    "threshold": round(thr, 3),
                    "segments_s": "; ".join(f"{(s + off) / fps:.1f}-{(e + off) / fps:.1f}"
                                            for s, e in segs),
                    "clips_s": "; ".join(f"{(s + off) / fps:.1f}-{(e + off) / fps:.1f}"
                                         for s, e in kept),
                    "kept_s": round(sum(e - s for s, e in kept) / fps, 1),
                    "dropped_parts": max(len(parts) - len(kept), 0),
                    "full_body_rule": r.id in a.full_body,
                    "result": "no exercise segment -> dropped" if not kept else ""})
        for k, (s, e) in enumerate(kept):
            name = f"{r.exercise}/{r.video_name}" + (f"_c{k + 1}" if len(kept) > 1 else "")
            od = croot / name
            od.mkdir(parents=True, exist_ok=True)
            for j, t in enumerate(range(s, e)):
                src = vd / f"frame_{t:06d}.json"
                if src.exists():
                    shutil.copyfile(src, od / f"frame_{j:06d}.json")
            clips.append({"name": name, "class": r.exercise, "plan_id": r.id,
                          "source_video": f"{r.exercise}/{r.video_name}", "source_file": r.file,
                          "frames_dir": f"{a.frames}/{r.exercise}/{r.video_name}",
                          "first_frame": s, "last_frame": e - 1,
                          "start_s": round((s + off) / fps, 2), "end_s": round((e + off) / fps, 2),
                          "frames": e - s, "effective_fps": fps, "camera_view": r.camera_view,
                          "channel": r.channel, "channel_key": r.channel_key,
                          "variation": r.variation})
        plots.append((r, sm, thr, segs, kept, fps, off))
        print(f"{r.id} {r.exercise}/{r.video_name}: {rep[-1]['clips_s'] or 'DROPPED'}", flush=True)
    pd.DataFrame(clips).to_csv(REPO / a.out, index=False, encoding="utf-8")
    pd.DataFrame(rep).to_csv(REPO / a.report, index=False, encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = REPO / a.plots
    pdir.mkdir(parents=True, exist_ok=True)
    for pg in range(0, len(plots), 10):
        fig, axes = plt.subplots(10, 1, figsize=(12, 20))
        for ax, (r, sm, thr, segs, kept, fps, off) in zip(axes, plots[pg:pg + 10]):
            t = (np.arange(len(sm)) + off) / fps
            ax.plot(t, sm, lw=0.8)
            ax.axhline(thr, color="grey", ls="--", lw=0.8)
            for s, e in kept:
                ax.axvspan((s + off) / fps, (e + off) / fps, color="green", alpha=0.2)
            ax.set_title(f"{r.id} {r.exercise}/{r.video_name}", fontsize=8, loc="left")
            ax.tick_params(labelsize=7)
        for ax in axes[len(plots[pg:pg + 10]):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(pdir / f"motion_{pg // 10 + 1}.png", dpi=80)
        plt.close(fig)
    print(f"{len(clips)} clips from {len(res)} videos -> {a.out}")


if __name__ == "__main__":
    main()
