"""Step 2a: save the frames of the new training videos (trimmed segment only) as JPGs,
in the same layout as data/processed/frames, into a NEW folder.

Same as the Kaggle frames (src/pipeline/extract_frames.py): every frame (no sampling),
JPEG quality 92, frame_000000.jpg ... . One difference, for disk space: frames wider
than --max-width (default 1920 = the widest Kaggle video) are downscaled to that width
(aspect kept); MediaPipe downscales its input anyway.

Selection comes from results/stage_4_new_data/check/videos.csv (Step 1): videos listed
in --skip (duplicates) are not extracted. Output name: <plan class>/new_<file stem>.
Writes data/metadata/video_metadata_new.csv (UTF-8). Refuses to overwrite a video
folder that already has frames.

  python scripts/extract_new_frames.py --videos ../dataset/downloaded_videos_new
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--check", default="results/stage_4_new_data/check/videos.csv")
    ap.add_argument("--out-root", default="data/processed/frames_new")
    ap.add_argument("--meta-out", default="data/metadata/video_metadata_new.csv")
    ap.add_argument("--max-width", type=int, default=1920)
    ap.add_argument("--skip", nargs="*", default=[], help="files (relative to --videos) to skip")
    a = ap.parse_args()
    vroot = (REPO / a.videos).resolve()
    out_root = REPO / a.out_root
    if out_root.resolve() == (REPO / "data/processed/frames").resolve():
        sys.exit("refusing to write into the Kaggle frames folder")
    chk = pd.read_csv(REPO / a.check)
    rows = []
    for r in chk.itertuples():
        if r.file in a.skip:
            print(f"skip {r.file}")
            continue
        cls = str(r.plan_class).split(";")[0] if isinstance(r.plan_class, str) and r.plan_class \
            else r.folder_class
        name = "new_" + Path(r.file).stem
        od = out_root / cls / name
        if od.exists() and any(od.glob("frame_*.jpg")):
            sys.exit(f"{od} already has frames; refusing to overwrite")
        od.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(vroot / r.file))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s0 = int(round(r.trim_start_s * fps)) if np.isfinite(r.trim_start_s) else 0
        s1 = min(int(round(r.trim_end_s * fps)) if np.isfinite(r.trim_end_s) else n, n)
        note = ""
        if s0 >= n:                       # trim window outside the file (N008): keep all,
            s0, s1, note = 0, n, "trim_ignored_beyond_end"   # flagged for a decision
        cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
        saved, w0, h0 = 0, None, None
        for _ in range(s0, s1):
            ok, fr = cap.read()
            if not ok:
                break
            h0, w0 = fr.shape[:2]
            if w0 > a.max_width:
                fr = cv2.resize(fr, (a.max_width, int(round(h0 * a.max_width / w0))),
                                interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(od / f"frame_{saved:06d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
        cap.release()
        rows.append({"exercise": cls, "video_name": name, "filename": Path(r.file).name,
                     "source_file": r.file, "plan_ids": r.plan_ids, "orig_fps": fps,
                     "orig_frame_count": n, "sampling_interval": 1,
                     "extracted_frame_count": saved, "effective_fps": fps,
                     "width": w0, "height": h0,
                     "saved_width": min(w0, a.max_width) if w0 else None,
                     "trim_start_s": r.trim_start_s, "trim_end_s": r.trim_end_s,
                     "first_frame": s0, "status": "ok" if saved else "error: no frames",
                     "note": note})
        print(f"{cls}/{name}: {saved} frames ({s0}-{s1 - 1}) {note}", flush=True)
    pd.DataFrame(rows).to_csv(REPO / a.meta_out, index=False, encoding="utf-8")
    print(f"{len(rows)} videos -> {out_root}; metadata {a.meta_out}")


if __name__ == "__main__":
    main()
