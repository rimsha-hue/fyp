"""Build the clip manifest (UTF-8 CSV) from subjects.csv + video_metadata.csv
+ an audit table, with duplicate hashes and flags.

  python scripts/build_manifest.py --subjects data/metadata/subjects.csv \
      --audit results/stage_0b_v2/audit_per_video.csv \
      --rel-root data/processed/skeletons_rel_v2 --hash-videos \
      --out results/stage_1_split/manifest.csv
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.manifest import build_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", required=True)
    ap.add_argument("--video-meta", default="data/metadata/video_metadata.csv")
    ap.add_argument("--audit", default="results/stage_0_original/audit_per_video.csv")
    ap.add_argument("--known-issues", default="data/metadata/known_issues.csv")
    ap.add_argument("--rel-root", default="data/processed/skeletons_rel")
    ap.add_argument("--raw-root", default="data/raw/videos")
    ap.add_argument("--hash-videos", action="store_true")
    ap.add_argument("--out", default="results/stage_1_split/manifest.csv")
    a = ap.parse_args()
    m = build_manifest(REPO / a.subjects, REPO / a.video_meta, REPO / a.audit,
                       REPO / a.known_issues, REPO / a.rel_root, REPO / a.raw_root,
                       a.hash_videos)
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out, index=False, encoding="utf-8")
    print(f"{len(m)} rows -> {out}")
    flagged = m[m["flags"] != ""][["name", "flags"]]
    print(f"{len(flagged)} flagged clips:\n{flagged.to_string(index=False)}")
    print(f"clips without subject_id: {(m.subject_id == '').sum()}")
    for col in ("video_sha256", "skeleton_sha256"):
        h = m[col][m[col] != ""]
        print(f"duplicate {col}: {h.duplicated(keep=False).sum()} clips")


if __name__ == "__main__":
    main()
