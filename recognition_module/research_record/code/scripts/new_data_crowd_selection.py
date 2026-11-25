"""Instagram batch (2026-11-20): person selection on crowded clips, pose[0] vs clip-level
track selection (src/research/quality.select_exerciser: coverage x (size + motion)).
CPU, read-only on the skeletons; nothing is trained.

Background: the October blind check (RESULTS_LEDGER row 3, stage_3_gate_check) found tracks
no better than pose[0] (0.62 vs 0.63 correct). Rimsha's rule (fixed before running):
measure it again on the crowded Instagram clips; use tracks ONLY if clearly better there,
otherwise keep pose[0].

Per clip (clips table of new_data_recut.py, both selections on the same clip folder):
  frames            clip length
  multi             frames with 2 detected poses
  differ_person     frames where tracks keeps the OTHER pose (index 1) instead of pose[0]
  track_drops       frames where pose[0] exists but tracks has no pose (other person's track)
  differ_pct        (differ_person + track_drops) / frames
Overlay sheets (local): up to --n disagreement frames per clip, pose[0] skeleton GREEN,
track skeleton MAGENTA (none drawn = track dropped the frame), plus 4 agreement frames for
context. The frames are then judged by eye ("which skeleton is on the person doing the
exercise?") and the counts go to crowd_selection_judged.csv.
Decision rule (fixed before looking): tracks is chosen only if, over all disagreement frames
judged, tracks is right on >= 80 % AND disagreements cover >= 5 % of the crowded clips'
frames; otherwise pose[0].

  python scripts/new_data_crowd_selection.py
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip  # noqa: E402

CROWD = ["I011", "I003", "I005", "I006", "I009", "I030", "I042", "I019"]
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]
W = 300


def draw(im, xy, col):
    h, w = im.shape[:2]
    if xy is None or not np.isfinite(xy).all():
        return
    p = (xy * [w, h]).astype(int)
    for a, b in BONES:
        cv2.line(im, tuple(p[a]), tuple(p[b]), col, 3)
    for j in range(11, 29):
        cv2.circle(im, tuple(p[j]), 4, col, -1)


def tile(frames_dir, t, xy0, xyt, label):
    im = cv2.imread(str(frames_dir / f"frame_{t:06d}.jpg"))
    draw(im, xy0, (0, 255, 0))
    draw(im, xyt, (255, 0, 255))
    im = cv2.resize(im, (W, int(W * im.shape[0] / im.shape[1])))
    cv2.rectangle(im, (0, 0), (W, 22), (0, 0, 0), -1)
    cv2.putText(im, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/metadata/new_clips_v3.csv")
    ap.add_argument("--clips-root", default="data/processed/skeletons_v2_new_v3_clips")
    ap.add_argument("--out", default="results/stage_4_new_data_v3/crowd_selection")
    ap.add_argument("--ids", nargs="*", default=CROWD)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    out = REPO / a.out
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(REPO / a.clips)
    clips = clips[clips["plan_id"].isin(a.ids)]
    cfg, rows, rng = QualityConfig(), [], np.random.default_rng(0)
    for c in clips.itertuples():
        d = REPO / a.clips_root / c.name
        g0 = gate_clip(d, cfg, selection="pose0")
        gt = gate_clip(d, cfg, selection="tracks")
        T = len(g0["present"])
        ch0, cht = g0["choice"], gt["choice"]
        differ = (ch0 >= 0) & (cht >= 0) & (cht != ch0)
        drops = (ch0 >= 0) & (cht < 0)
        info = gt["selection_info"]
        rows.append({"clip": c.name, "plan_id": c.plan_id, "frames": T,
                     "multi": int((g0["n_candidates"] > 1).sum()),
                     "differ_person": int(differ.sum()), "track_drops": int(drops.sum()),
                     "differ_pct": round(100 * (differ | drops).mean(), 1),
                     "n_tracks": info.get("n_tracks"), "stitched": info.get("stitched_pieces"),
                     "pose0_present_pct": round(100 * g0["present"].mean(), 1),
                     "tracks_present_pct": round(100 * gt["present"].mean(), 1)})
        dis = np.where(differ | drops)[0]
        pick = np.sort(rng.choice(dis, min(a.n, len(dis)), replace=False)) if len(dis) else []
        agree = np.where(~(differ | drops) & (ch0 >= 0))[0]
        ctx = agree[np.linspace(0, len(agree) - 1, 4).round().astype(int)] if len(agree) else []
        fd = REPO / c.frames_dir
        tiles = []
        for t in list(pick) + list(ctx):
            kind = "DIFF" if differ[t] else ("DROP" if drops[t] else "same")
            tiles.append(tile(fd, int(c.first_frame) + int(t), g0["img"][t] if ch0[t] >= 0 else None,
                              gt["img"][t] if cht[t] >= 0 else None,
                              f"{c.name.split('/')[1][:24]} t={t} {kind}"))
        if tiles:
            h = max(x.shape[0] for x in tiles)
            tiles = [np.pad(x, ((0, h - x.shape[0]), (0, 0), (0, 0))) for x in tiles]
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
            cv2.imwrite(str(out / "sheets" / f"{c.name.replace('/', '__')}.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "crowd_selection.csv", index=False, encoding="utf-8")
    tot = df[["frames", "multi", "differ_person", "track_drops"]].sum()
    print(f"\nTOTAL frames {tot.frames}, multi {tot.multi}, differ {tot.differ_person}, "
          f"track drops {tot.track_drops} "
          f"({100 * (tot.differ_person + tot.track_drops) / tot.frames:.1f} %)")


if __name__ == "__main__":
    main()
