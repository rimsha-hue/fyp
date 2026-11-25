"""Stage 1: subjects template and clip manifest.

Manifest = one row per raw video (652, incl. the unreadable dbp_4), merging
  subjects.csv (hand-labelled subject_id, camera_view, notes)
  video_metadata.csv (fps, header vs decoded frame counts, status)
  audit table (frames, no-pose frames, longest gap, multi-person frames)
  hashes (raw video file, relative.npy) for duplicate detection
  flags (unreadable, no_skeleton, truncated, header_mismatch, known issues, ...)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

TEMPLATE_COLUMNS = ["class", "video", "subject_id", "camera_view", "source_or_notes"]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def view_hint(rel_npy: Path) -> str:
    """Rough camera view from world-coordinate shoulders: share of the
    shoulder vector lying along the image x axis (1 = front/back, 0 = side)."""
    if not Path(rel_npy).exists():
        return ""
    x = np.load(rel_npy)
    ok = np.any(x != 0, axis=(1, 2))
    if ok.sum() < 3:
        return ""
    s = x[ok, 12] - x[ok, 11]
    r = float(np.median(np.abs(s[:, 0]) / (np.linalg.norm(s, axis=1) + 1e-6)))
    return "front_or_back" if r > 0.8 else "side" if r < 0.4 else "oblique"


def read_known_issues(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if path and Path(path).exists():
        for _, r in pd.read_csv(path).iterrows():
            out.setdefault(f"{r['class']}/{r['video']}", []).append(str(r["flag"]))
    return out


def make_template(video_meta: Path, audit: Path, known_issues: Path | None,
                  rel_root: Path | None = None) -> pd.DataFrame:
    vm = pd.read_csv(video_meta)
    au = pd.read_csv(audit)
    names = sorted(set(zip(vm.exercise, vm.video_name)) | set(zip(au["class"], au.video)))
    issues = read_known_issues(known_issues)
    rows = []
    status = dict(zip(zip(vm.exercise, vm.video_name), vm.status))
    for c, v in names:
        notes = list(issues.get(f"{c}/{v}", []))
        if status.get((c, v), "").startswith("error"):
            notes.append("unreadable")
        hint = view_hint(rel_root / c / v / "relative.npy") if rel_root else ""
        rows.append({"class": c, "video": v, "subject_id": "", "camera_view": "",
                     "source_or_notes": ";".join(notes), "camera_view_hint": hint})
    return pd.DataFrame(rows)


def build_manifest(subjects: Path, video_meta: Path, audit: Path,
                   known_issues: Path | None = None, rel_root: Path | None = None,
                   raw_root: Path | None = None, hash_videos: bool = False,
                   truncated_below: float = 0.5, multi_person_above: float = 0.2,
                   ) -> pd.DataFrame:
    vm = pd.read_csv(video_meta).rename(columns={"exercise": "class", "video_name": "video"})
    au = pd.read_csv(audit)
    sj = pd.read_csv(subjects, dtype=str).fillna("")
    for col in TEMPLATE_COLUMNS:
        if col not in sj:
            raise ValueError(f"subjects file lacks column {col}")
    dupl = sj.duplicated(["class", "video"])
    if dupl.any():
        raise ValueError(f"duplicate rows in subjects file: "
                         f"{sj.loc[dupl, ['class', 'video']].values.tolist()}")

    m = vm.merge(au, on=["class", "video"], how="outer", suffixes=("_meta", ""))
    m = m.merge(sj[TEMPLATE_COLUMNS], on=["class", "video"], how="left")
    m["subject_id"] = m["subject_id"].fillna("")
    m["name"] = m["class"] + "/" + m["video"]
    issues = read_known_issues(known_issues)

    flags, vhash, shash = [], [], []
    for _, r in m.iterrows():
        f = list(issues.get(r["name"], []))
        st = str(r.get("status", ""))
        if st.startswith("error"):
            f.append("unreadable")
        if pd.isna(r.get("frames")):
            f.append("no_skeleton")
        hdr, ext = r.get("orig_frame_count"), r.get("extracted_frame_count")
        if pd.notna(hdr) and pd.notna(ext) and hdr > 0:
            if ext / hdr < truncated_below:
                f.append("truncated")
            elif st == "mismatch":
                f.append("header_mismatch")
        if pd.notna(r.get("frames")) and r["frames"] > 0 and \
                r.get("multi_person", 0) / r["frames"] > multi_person_above:
            f.append("multi_person")
        flags.append(";".join(dict.fromkeys(f)))

        npy = Path(rel_root) / r["class"] / r["video"] / "relative.npy" if rel_root else None
        shash.append(file_sha256(npy) if npy is not None and npy.exists() else "")
        vh = ""
        if hash_videos and raw_root and isinstance(r.get("filename"), str):
            for d in (r["class"], r["class"].replace("_", " ")):
                p = Path(raw_root) / d / r["filename"]
                if p.exists():
                    vh = file_sha256(p)
                    break
        vhash.append(vh)
    m["flags"], m["video_sha256"], m["skeleton_sha256"] = flags, vhash, shash
    first = ["name", "class", "video", "subject_id", "camera_view", "source_or_notes",
             "flags", "frames", "no_pose", "no_pose_pct", "longest_gap", "multi_person"]
    return m[first + [c for c in m.columns if c not in first]].sort_values("name") \
        .reset_index(drop=True)
