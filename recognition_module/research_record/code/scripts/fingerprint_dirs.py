"""Fingerprint folders (file count, total bytes, newest mtime) and optionally
compare with an earlier fingerprint, to prove a folder was not modified.

  python scripts/fingerprint_dirs.py --dirs data/processed/skeletons data/processed/skeletons_rel \
      --compare results/stage_0b_v2/v1_fingerprint_before.json \
      --out results/stage_0b_v2/v1_fingerprint_after.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def fingerprint(root: Path) -> dict:
    n = size = 0
    newest = 0.0
    for dp, _, fn in os.walk(root):
        for f in fn:
            st = os.stat(os.path.join(dp, f))
            n += 1
            size += st.st_size
            newest = max(newest, st.st_mtime)
    return {"files": n, "bytes": size, "newest_mtime": newest}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--compare")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    now = {d: fingerprint(REPO / d) for d in a.dirs}
    report = {"fingerprint": now}
    ok = True
    if a.compare:
        before = json.loads((REPO / a.compare).read_text(encoding="utf-8"))
        before = before.get("fingerprint", before)    # files written by this script
        report["unchanged"] = {d: before.get(d) == now[d] for d in a.dirs}
        ok = all(report["unchanged"].values())
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
