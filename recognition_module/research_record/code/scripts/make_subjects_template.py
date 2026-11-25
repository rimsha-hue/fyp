"""Write the subjects.csv template to fill by hand (UTF-8).

Columns: class, video, subject_id, camera_view, source_or_notes
(+ camera_view_hint, computed from world-coordinate shoulders).
One row per raw video (incl. the unreadable dbp_4). Never overwrites an
existing file unless --force.

  python scripts/make_subjects_template.py
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.manifest import make_template  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-meta", default="data/metadata/video_metadata.csv")
    ap.add_argument("--audit", default="results/stage_0_original/audit_per_video.csv")
    ap.add_argument("--known-issues", default="data/metadata/known_issues.csv")
    ap.add_argument("--rel-root", default="data/processed/skeletons_rel")
    ap.add_argument("--out", default="data/metadata/subjects_template.csv")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = REPO / a.out
    if out.exists() and not a.force:
        sys.exit(f"{out} exists; use --force to overwrite")
    df = make_template(REPO / a.video_meta, REPO / a.audit, REPO / a.known_issues,
                       REPO / a.rel_root)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"{len(df)} rows -> {out}")
    print(df.camera_view_hint.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
