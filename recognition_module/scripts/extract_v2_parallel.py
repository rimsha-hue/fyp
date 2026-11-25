"""Run src/pipeline/extract_all_skeletons.py in N parallel worker processes.

Classes are split into N groups balanced by frame count (largest first, each
to the currently smallest group). Every frame JSON gets an 'extraction' block
(--log-settings) and the second pose (--store-extra-poses). A manifest
(extraction_manifest_<start>.json) and per-worker logs go to <out-root>_logs/
(a sibling folder, so no non-class folder appears inside the class tree),
one set per launch (a resumed run never overwrites an earlier record).
The v1 folders (data/processed/skeletons, skeletons_rel) are refused.

  python scripts/extract_v2_parallel.py --dry-run
  python scripts/extract_v2_parallel.py --workers 6 --model heavy \
      --running-mode IMAGE --confidence 0.5 \
      --out-root data/processed/skeletons_v2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V1_DIRS = {(REPO / "data/processed/skeletons").resolve(),
           (REPO / "data/processed/skeletons_rel").resolve()}


def balance(counts: dict[str, int], n: int) -> list[list[str]]:
    groups = [[] for _ in range(n)]
    load = [0] * n
    for cls in sorted(counts, key=counts.get, reverse=True):
        k = load.index(min(load))
        groups[k].append(cls)
        load[k] += counts[cls]
    return [sorted(g) for g in groups if g]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--frames-root", type=Path, default=REPO / "data/processed/frames")
    ap.add_argument("--out-root", type=Path, default=REPO / "data/processed/skeletons_v2")
    ap.add_argument("--model", default="heavy", choices=["lite", "full", "heavy"])
    ap.add_argument("--running-mode", default="IMAGE", choices=["IMAGE", "VIDEO"])
    ap.add_argument("--num-poses", type=int, default=2)
    ap.add_argument("--confidence", type=float, default=0.5)
    ap.add_argument("--classes", nargs="+", help="restrict to these classes")
    ap.add_argument("--poll", type=int, default=60, help="progress interval (s)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_root = args.out_root.resolve()
    if out_root in V1_DIRS:
        sys.exit(f"refusing to write into a v1 folder: {out_root}")

    counts = {p.name: sum(1 for _ in p.glob("*/frame_*.jpg"))
              for p in sorted(args.frames_root.iterdir()) if p.is_dir()}
    if args.classes:
        counts = {c: counts[c] for c in args.classes}
    total = sum(counts.values())
    groups = balance(counts, args.workers)

    cmds = []
    for g in groups:
        cmds.append([sys.executable, str(REPO / "src/pipeline/extract_all_skeletons.py"),
                     "--frames-root", str(args.frames_root),
                     "--skeletons-root", str(out_root),
                     "--model", args.model,
                     "--running-mode", args.running_mode,
                     "--num-poses", str(args.num_poses),
                     "--confidence", str(args.confidence),
                     "--log-settings", "--store-extra-poses",
                     "--no-default-skip", "--no-progress",
                     "--only", *g])

    print(f"{len(counts)} classes, {total} frames -> {out_root}")
    for k, g in enumerate(groups):
        print(f"  worker {k}: {sum(counts[c] for c in g):6d} frames  {g}")
    if args.dry_run:
        print("\n".join(" ".join(f'"{a}"' if " " in a else a for a in c) for c in cmds))
        return

    logs = out_root.parent / f"{out_root.name}_logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest_path = logs / f"extraction_manifest_{stamp}.json"
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                         text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           cwd=REPO, capture_output=True, text=True).stdout
    manifest = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_hash": git, "tracked_changes_at_start": dirty.splitlines(),
        "model": args.model, "running_mode": args.running_mode,
        "num_poses": args.num_poses, "confidence": args.confidence,
        "frames_root": str(args.frames_root), "out_root": str(out_root),
        "classes": counts, "total_frames": total, "groups": groups,
        "commands": cmds,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    t0 = time.time()
    procs = []
    for k, c in enumerate(cmds):
        fh = open(logs / f"worker_{k}_{stamp}.log", "w", encoding="utf-8")
        procs.append((subprocess.Popen(c, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT),
                      fh))
    while any(p.poll() is None for p, _ in procs):
        time.sleep(args.poll)
        done = sum(1 for c in counts for _ in (out_root / c).glob("*/frame_*.json"))
        el = time.time() - t0
        eta = el / max(done, 1) * (total - done)
        print(f"[{el / 60:5.1f} min] {done}/{total} JSONs ({100 * done / total:.1f}%), "
              f"ETA {eta / 60:.0f} min, running {sum(p.poll() is None for p, _ in procs)}",
              flush=True)
    for _, fh in procs:
        fh.close()

    codes = [p.returncode for p, _ in procs]
    done = sum(1 for c in counts for _ in (out_root / c).glob("*/frame_*.json"))
    manifest.update(finished=datetime.now().isoformat(timespec="seconds"),
                    minutes=round((time.time() - t0) / 60, 1),
                    exit_codes=codes, json_count=done, complete=done == total)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"exit codes {codes}; {done}/{total} JSONs; "
          f"{(time.time() - t0) / 60:.1f} min")
    if any(codes) or done != total:
        sys.exit("extraction incomplete; see logs in " + str(logs))


if __name__ == "__main__":
    main()
