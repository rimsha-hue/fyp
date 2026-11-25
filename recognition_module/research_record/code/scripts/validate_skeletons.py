"""Validate a skeleton-JSON tree against the frame tree (read-only).

Checks every frame JSON parses, has the required keys and (for v2) one
consistent 'extraction' settings block; checks JSON count == frame count per
video. Writes a UTF-8 JSON report.

  python scripts/validate_skeletons.py --skeletons data/processed/skeletons_v2 \
      --out results/stage_0b_v2/validate_v2.json
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE_KEYS = {"frame", "has_pose", "num_poses_detected", "joints", "world_joints"}
V2_KEYS = {"extraction", "primary_bbox", "other_poses"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--v1", action="store_true", help="do not require v2-only keys")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sk, fr = REPO / a.skeletons, REPO / a.frames
    req = BASE_KEYS if a.v1 else BASE_KEYS | V2_KEYS

    bad, settings, n, done = [], Counter(), 0, 0
    classes = sorted(p.name for p in sk.iterdir() if p.is_dir())
    for cls in classes:
        for vid in sorted(os.listdir(sk / cls)):
            for f in os.listdir(sk / cls / vid):
                if not f.endswith(".json"):
                    continue
                n += 1
                p = sk / cls / vid / f
                try:
                    j = json.loads(p.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    bad.append({"file": str(p), "why": f"parse error {e.__class__.__name__}"})
                    continue
                miss = req - set(j)
                if miss:
                    bad.append({"file": str(p), "why": f"missing {sorted(miss)}"})
                    continue
                if "extraction" in j:
                    settings[json.dumps(j["extraction"], sort_keys=True)] += 1
        done += 1
        print(f"  checked class {done}/{len(classes)}: {cls}", flush=True)

    incomplete = []
    for cls in sorted(os.listdir(fr)):
        for vid in sorted(os.listdir(fr / cls)):
            nf = sum(f.endswith(".jpg") for f in os.listdir(fr / cls / vid))
            d = sk / cls / vid
            nj = sum(f.endswith(".json") for f in os.listdir(d)) if d.is_dir() else 0
            if nj != nf:
                incomplete.append({"video": f"{cls}/{vid}", "json": nj, "frames": nf})

    report = {"skeletons": a.skeletons, "json_files": n, "bad_files": bad,
              "distinct_settings": len(settings),
              "settings": [{"count": c, "extraction": json.loads(s)}
                           for s, c in settings.items()],
              "incomplete_videos": incomplete, "ok": not bad and not incomplete and
              (a.v1 or len(settings) == 1)}
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{n} JSONs, {len(bad)} bad, {len(settings)} distinct settings, "
          f"{len(incomplete)} incomplete videos -> {'OK' if report['ok'] else 'PROBLEM'}")
    print(f"report: {out}")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
