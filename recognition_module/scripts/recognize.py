"""Recognise exercises in a video or a skeleton-frames JSON (docs/RECOGNITION_API.md).

  python scripts/recognize.py --video X.mp4 [--device cpu] [--out out.json]
  python scripts/recognize.py --skeleton frames.json [--device cpu] [--out out.json]

Prints a table of the sets found; --out writes the full JSON (sets, set_events, events,
clip_option_d). Refuses Stage 9 test clips and Fit3D s08-s11 (research guard).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.inference.recognize import (check_allowed, load_recognizer, recognize_skeleton,  # noqa: E402
                                     recognize_video)


def table(out: dict) -> str:
    rows = [f"{'set':>3}  {'label':<20} {'conf':>5}  {'t_start':>7}  {'t_end':>7}  {'preds':>5}  top3"]
    for s in out["sets"]:
        top = ", ".join(f"{l} {p:.2f}" for l, p in s["top3"])
        rows.append(f"{s['set_id']:>3}  {s['label']:<20} {s['label_conf']:>5.2f}  {s['t_start']:>7.2f}  "
                    f"{s['t_end']:>7.2f}  {s['n_predictions']:>5}  {top}")
    if not out["sets"]:
        rows.append("  (no sets)")
    d = out.get("clip_option_d")
    rows.append(f"clip_option_d (offline, whole clip): "
                + ("none" if d is None else f"{d['label']} {max(d['probs']):.3f} ({d['n_windows']} windows)"))
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file (MediaPipe runs with the demo/training settings)")
    src.add_argument("--skeleton", help='JSON: list of frames, or {"frames": [...], "fps": optional}')
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda:0")
    ap.add_argument("--out", help="write the full result JSON here")
    ap.add_argument("--no-events", action="store_true", help="leave the per-0.5 s events out of --out")
    ap.add_argument("--no-clip-option-d", action="store_true", help="skip the offline whole-clip result")
    a = ap.parse_args()

    path = a.video or a.skeleton
    check_allowed(path)
    rec = load_recognizer(a.device)
    t0 = time.perf_counter()
    kw = {"events": not a.no_events, "clip_option_d": not a.no_clip_option_d}
    if a.video:
        out = recognize_video(path, rec, **kw)
    else:
        out = recognize_skeleton(json.loads(Path(path).read_text(encoding="utf-8")), rec, **kw)
    wall = time.perf_counter() - t0
    i = out["input"]
    print(f"{Path(path).name}: {i['frames']} frames ({i['frames_with_body']} with a body), "
          f"{i['duration_s']:.1f} s at {i['fps']:.2f} fps; {rec.model_version} on {rec.device}; "
          f"status {out['status']}; {wall:.1f} s")
    print(table(out))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
