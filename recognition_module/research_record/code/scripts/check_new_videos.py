"""Step 1 check of newly downloaded training videos (CPU, read-only on the videos).

- plan <-> files: every file matched to a plan row by file name (and the class folder
  vs the plan's exercise); lists files without a row, rows without a file, rows sharing
  one file name or one id, rows with an empty person/channel or URL, blank rows,
  rows not marked done, and file names whose view word disagrees with camera_view
- trim windows from the plan's notes ("start from 0:56-1:58", "from 0:30", also the
  typos "star"/"form"): only that segment is used for the duration check, the
  thumbnails, the similarity and the contact sheets (and later for the skeletons)
- per video: readable?, full duration, fps, resolution, frame count, used segment;
  flags when the USED segment is < --min-s or > --max-s seconds
- duplicates: SHA-256 within the new set and against the existing Kaggle videos;
  visual similarity = mean over 5 frames of the new video of the best normalised
  64x36 grey correlation with any of 5 frames of another video (new or Kaggle);
  pairs >= --sim are listed
- contact sheets: 6 frames per video, 8 videos per page (local only)

  python scripts/check_new_videos.py --videos ../dataset/downloaded_videos_new \
      --plan data/metadata/new_videos_plan.csv --out results/stage_4_new_data/check

Instagram batch (2026-11-20): folders Deadlift / Lateral_Raises / Squats, plan
data/metadata/new_videos_plan_ig.csv (built from instagram_clips_verdicts_2026-11-20.md; its
notes carry no trim words, so the whole file is checked and extracted; trims are applied
later as reviewed cuts in new_data_recut.py):
  python scripts/check_new_videos.py --videos ../../new_vidoes_3_exercises \
      --plan data/metadata/new_videos_plan_ig.csv --out results/stage_4_new_data_v3/check
"""
import argparse
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FOLDER_CLASS = {"bicep curl": "barbell_biceps_curl", "chest fly": "chest_fly_machine",
                "chin up": "pull_up", "deadlift": "deadlift", "dips": "tricep_dips",
                "knee raise": "leg_raises", "lateral raise": "lateral_raise",
                "leg raise": "leg_raises", "pull up": "pull_up", "push up": "push_up",
                "squat": "squat", "tricep": "tricep_pushdown",
                "squats": "squat", "lateral_raises": "lateral_raise"}   # Instagram batch
VIEW_WORDS = {"front": "front", "side": "side", "back": "back"}
TIME = re.compile(r"(\d+):(\d{2})")


def parse_trim(note: str):
    """(start_s, end_s or None) from a note such as 'start from 0:56-1:58' or
    'star from 0:28'; (None, None) when the note has no trim instruction."""
    if not re.search(r"\b(start|star|from|form)\b", note.lower()):
        return None, None
    ts = [int(m) * 60 + int(s) for m, s in TIME.findall(note)]
    if not ts:
        return None, None
    return float(ts[0]), (float(ts[1]) if len(ts) > 1 else None)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_grey(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((g - g.mean()) / (g.std() + 1e-6)).ravel()


def video_info(path, trim=(None, None), n_thumbs=5, n_sheet=6):
    cap = cv2.VideoCapture(str(path))
    info = {"readable": cap.isOpened()}
    if not cap.isOpened():
        return info, [], []
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info.update(fps=round(fps, 3), frames_header=n,
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    info["full_duration_s"] = round(n / fps, 2) if fps else np.nan
    s0 = int(round(trim[0] * fps)) if trim[0] is not None and fps else 0
    s1 = int(round(trim[1] * fps)) if trim[1] is not None and fps else n
    s1 = min(s1, n)
    info.update(trim_start_s=trim[0], trim_end_s=trim[1], used_first_frame=s0,
                used_last_frame=s1 - 1, used_frames=max(s1 - s0, 0))
    info["trim_beyond_end"] = bool(s0 >= n)
    lo, hi = s0, max(s1 - 1, s0)
    want = sorted(set(np.linspace(lo, hi, n_thumbs).round().astype(int)) |
                  set(np.linspace(lo, hi, n_sheet).round().astype(int)))
    grabbed = {}
    for t in want:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, im = cap.read()
        if ok:
            grabbed[int(t)] = im
    cap.release()
    info["frames_sampled_ok"] = len(grabbed)
    info["duration_s"] = round(info["used_frames"] / fps, 2) if fps else np.nan  # used part
    th = [norm_grey(grabbed[t]) for t in np.linspace(lo, hi, n_thumbs).round()
          .astype(int) if t in grabbed]
    sh = [grabbed[t] for t in np.linspace(lo, hi, n_sheet).round().astype(int)
          if t in grabbed]
    return info, th, sh


def kaggle_thumbs(frames_root, name, k=5):
    files = sorted((frames_root / name).glob("frame_*.jpg"))
    out = []
    for i in np.linspace(0, len(files) - 1, k).round().astype(int) if files else []:
        im = cv2.imread(str(files[i]))
        if im is not None:
            out.append(norm_grey(im))
    return out


def sim(a, b):
    """mean over frames of a of the best correlation with any frame of b"""
    if not a or not b:
        return np.nan
    A, B = np.stack(a), np.stack(b)
    return float((A @ B.T / A.shape[1]).max(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--plan", default="data/metadata/new_videos_plan.csv")
    ap.add_argument("--kaggle-meta", default="data/metadata/video_metadata.csv")
    ap.add_argument("--kaggle-raw", default="data/raw/videos")
    ap.add_argument("--kaggle-frames", default="data/processed/frames")
    ap.add_argument("--min-s", type=float, default=8.0)
    ap.add_argument("--max-s", type=float, default=60.0)
    ap.add_argument("--sim", type=float, default=0.9)
    ap.add_argument("--kaggle-cache", default="data/processed/cache_research/kaggle_index.npz",
                    help="cache of Kaggle video hashes + thumbnails (built once)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vroot = (REPO / a.videos).resolve()
    out = REPO / a.out
    (out / "sheets").mkdir(parents=True, exist_ok=True)

    # ---------------- plan <-> files
    plan = pd.read_csv(REPO / a.plan, encoding="utf-8-sig", dtype=str).fillna("")
    plan = plan.apply(lambda c: c.str.strip())
    plan["row"] = plan.index + 2                      # line in the CSV (header = 1)
    files = sorted(p for p in vroot.rglob("*") if p.is_file())
    issues = []
    blank = plan[(plan.drop(columns="row") == "").all(1)]
    for r in blank.itertuples():
        issues.append({"type": "blank_row", "row": r.row, "detail": ""})
    plan = plan.drop(blank.index)
    for col, kind in (("person_or_channel", "empty_person"), ("source_url", "empty_url")):
        for r in plan[plan[col] == ""].itertuples():
            issues.append({"type": kind, "row": r.row, "detail": f"{r.id} {r.file_name}"})
    for r in plan[plan["done"].str.lower() != "yes"].itertuples():
        issues.append({"type": "not_done", "row": r.row, "detail": f"{r.id} {r.file_name}"})
    for fn, g in plan.groupby("file_name"):
        if len(g) > 1:
            issues.append({"type": "rows_share_file_name", "row": ";".join(map(str, g.row)),
                           "detail": f"{fn}: ids {', '.join(g.id)}; persons "
                                     f"{' | '.join(g.person_or_channel)}"})
    for i, g in plan.groupby("id"):
        if len(g) > 1:
            issues.append({"type": "rows_share_id", "row": ";".join(map(str, g.row)),
                           "detail": f"{i}: {', '.join(g.file_name)}"})
    for r in plan.itertuples():
        words = set(re.split(r"[_.]", r.file_name.lower()))
        named = {VIEW_WORDS[w] for w in words if w in VIEW_WORDS}
        if named and r.camera_view.lower() not in named:
            issues.append({"type": "view_in_name_differs", "row": r.row,
                           "detail": f"{r.id} {r.file_name}: camera_view={r.camera_view}"})
        st, en = parse_trim(r.notes)
        if st is not None:
            issues.append({"type": "note_trim (applied)", "row": r.row,
                           "detail": f"{r.id} {r.file_name}: '{r.notes}' -> use "
                                     f"{st:g}s-{'end' if en is None else f'{en:g}s'}"})
        elif r.notes:
            issues.append({"type": "note_other", "row": r.row,
                           "detail": f"{r.id} {r.file_name}: '{r.notes}'"})
    plan["trim"] = [parse_trim(n) for n in plan["notes"]]
    for fn, g in plan.groupby("file_name"):
        if len(set(g["trim"])) > 1:
            issues.append({"type": "rows_share_file_but_differ_in_trim",
                           "row": ";".join(map(str, g.row)), "detail": fn})
    plan_names = set(plan["file_name"])
    file_names = {f.name for f in files}
    for f in files:
        if f.name not in plan_names:
            issues.append({"type": "file_without_row", "row": "",
                           "detail": str(f.relative_to(vroot))})
    for fn in sorted(plan_names - file_names):
        issues.append({"type": "row_without_file", "row": ";".join(
            map(str, plan.loc[plan.file_name == fn, "row"])), "detail": fn})

    # ---------------- per video
    rows, thumbs, sheets = [], {}, {}
    for f in files:
        rel = str(f.relative_to(vroot)).replace("\\", "/")
        folder_cls = FOLDER_CLASS.get(f.parent.name.lower(), "")
        pr = plan[plan.file_name == f.name]
        info, th, sh = video_info(f, pr["trim"].iloc[0] if len(pr) else (None, None))
        r = {"file": rel, "folder_class": folder_cls,
             "plan_ids": ";".join(pr.id), "plan_class": ";".join(sorted(set(pr.exercise))),
             "plan_view": ";".join(sorted(set(pr.camera_view))),
             "plan_person": " | ".join(sorted(set(pr.person_or_channel))),
             "sha256": sha(f), "size_mb": round(f.stat().st_size / 2 ** 20, 2)}
        r.update(info)
        fl = []
        if not info.get("readable"):
            fl.append("unreadable")
        d = info.get("duration_s", np.nan)
        if np.isfinite(d) and d < a.min_s:
            fl.append(f"short<{a.min_s:g}s")
        if np.isfinite(d) and d > a.max_s:
            fl.append(f"long>{a.max_s:g}s")
        if folder_cls and pr.shape[0] and folder_cls not in set(pr.exercise):
            fl.append("folder_class_differs_from_plan")
        if info.get("trim_beyond_end"):
            fl.append("trim_start_after_end_of_video")
        r["flags"] = ";".join(fl)
        rows.append(r)
        thumbs[rel], sheets[rel] = th, sh
        print(f"  {rel}: {info.get('duration_s')} s {info.get('fps')} fps "
              f"{info.get('width')}x{info.get('height')} {r['flags']}", flush=True)
    vid = pd.DataFrame(rows)

    # ---------------- duplicates
    dups = []
    for h, g in vid.groupby("sha256"):
        if len(g) > 1:
            segs = {(r.trim_start_s, r.trim_end_s) for r in g.itertuples()}
            dups.append({"kind": "hash_within_new" + (" (different trim segments)"
                                                      if len(segs) == len(g) else ""),
                         "a": g.file.iloc[0], "b": ";".join(g.file.iloc[1:]), "sim": 1.0})
    km = pd.read_csv(REPO / a.kaggle_meta)
    kr, kf = REPO / a.kaggle_raw, REPO / a.kaggle_frames
    khash, kth = {}, {}
    cache = REPO / a.kaggle_cache
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        khash, kth = z["khash"].item(), z["kth"].item()
        print(f"kaggle index from cache: {len(khash)} hashes, {len(kth)} clips")
    else:
        for r in km.itertuples():
            name = f"{r.exercise}/{r.video_name}"
            for d in (r.exercise, r.exercise.replace("_", " ")):
                p = kr / d / r.filename
                if p.exists():
                    khash.setdefault(sha(p), name)
                    break
            kth[name] = kaggle_thumbs(kf, name)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, khash=np.array(khash, dtype=object), kth=np.array(kth, dtype=object))
        print(f"kaggle index built: {len(khash)} hashes, {len(kth)} clips -> {cache}")
    for v in vid.itertuples():
        if v.sha256 in khash:
            dups.append({"kind": "hash_vs_kaggle", "a": v.file, "b": khash[v.sha256], "sim": 1.0})
    names = list(vid.file)
    best_k = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            s = max(sim(thumbs[x], thumbs[y]), sim(thumbs[y], thumbs[x]))
            if s >= a.sim:
                dups.append({"kind": "visual_within_new", "a": x, "b": y, "sim": round(s, 3)})
        ks = sorted(((sim(thumbs[x], t), k) for k, t in kth.items() if t), reverse=True)[:1]
        best_k.append(ks[0] if ks else (np.nan, ""))
        if ks and ks[0][0] >= a.sim:
            dups.append({"kind": "visual_vs_kaggle", "a": x, "b": ks[0][1],
                         "sim": round(ks[0][0], 3)})
    vid["best_kaggle_match"] = [k for _, k in best_k]
    vid["best_kaggle_sim"] = [round(s, 3) for s, _ in best_k]
    vid.to_csv(out / "videos.csv", index=False, encoding="utf-8")
    pd.DataFrame(issues, columns=["type", "row", "detail"]).to_csv(
        out / "plan_issues.csv", index=False, encoding="utf-8")
    pd.DataFrame(dups, columns=["kind", "a", "b", "sim"]).to_csv(
        out / "duplicates.csv", index=False, encoding="utf-8")

    # ---------------- contact sheets
    W = 200
    for pg in range(0, len(names), 8):
        rws = []
        for x in names[pg:pg + 8]:
            tiles = []
            for im in sheets[x][:6]:
                im = cv2.resize(im, (W, int(W * im.shape[0] / im.shape[1])))[:150]
                tiles.append(np.pad(im, ((0, 150 - im.shape[0]), (0, 0), (0, 0))))
            while len(tiles) < 6:
                tiles.append(np.zeros((150, W, 3), np.uint8))
            row = np.hstack(tiles)
            lab = np.zeros((18, row.shape[1], 3), np.uint8)
            pr = vid[vid.file == x].iloc[0]
            cv2.putText(lab, f"{x} | plan: {pr.plan_ids} {pr.plan_class} {pr.plan_view} | "
                        f"{pr.get('duration_s')} s"[:150], (3, 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            rws += [lab, row]
        cv2.imwrite(str(out / "sheets" / f"new_videos_{pg // 8 + 1}.jpg"), np.vstack(rws))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print("\nPLAN ISSUES:\n" + (pd.DataFrame(issues).to_string(index=False) if issues else "none"))
    print("\nVIDEOS:\n" + vid[["file", "plan_ids", "plan_class", "readable", "full_duration_s",
                               "trim_start_s", "trim_end_s", "duration_s", "fps", "width",
                               "height", "flags", "best_kaggle_sim"]].to_string(index=False))
    print("\nDUPLICATES (>= sim or same hash):\n" +
          (pd.DataFrame(dups).to_string(index=False) if dups else "none"))


if __name__ == "__main__":
    main()
