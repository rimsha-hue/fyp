"""Stage 4 data fix: re-cut the new clips (CPU; no MediaPipe re-run, no training).

Order of rules (Rimsha 2026-11-11, "fix the data first"):
  1. Notes win: a plan row whose notes give a time ("start from 0:28", "0:42-0:58") is cut
     EXACTLY at those times; the motion cut is not used for it. When the note gives no end,
     the end is the end of the file unless the visual review (3) found non-exercise
     footage there. N008 keeps the decided whole file (its note lies beyond the file).
  2. Reviewed cuts (--manual, results/stage_4_new_data/recut/manual_cuts.csv): talking
     heads / close-ups / title, logo and end cards found by looking at every clip (1-fps
     strips); each row gives the kept windows of a video (file seconds) and the reason;
     an empty window = video dropped (duplicate footage, footage_dups.csv).
  3. All other clips keep their motion cut, with no-pose frames (cards, black frames)
     trimmed at the clip edges (runs >= --edge-len s) and the clip split at inner no-pose
     runs >= --inner-len s.
  Then, as in new_data_segments.py: windows > --max-clip s are split into equal parts, at
  most --max-clips per video, pieces < --min-len s dropped; names <video>[_c<k>].
Clip skeletons are copied (renumbered) from skeletons_v2_new into a NEW folder
(--clips-root, refuses to overwrite). Outputs: data/metadata/new_clips_v2.csv,
results/stage_4_new_data/recut/{note_cuts,clips_before_after}.csv.

  python scripts/new_data_recut.py            # dry run: tables only
  python scripts/new_data_recut.py --write

Instagram batch (Rimsha, 2026-11-20): the trim times of instagram_clips_verdicts_2026-11-20.md
are the reviewed cuts (results/stage_4_new_data_v3/recut/manual_cuts.csv, one row per video
with a time, reason = the report's words); clips without a time keep the motion cut (rule 3).
Non-exercise parts cut: intros, talking close-ups, selfies, re-racking, hands-only close-ups;
text overlays are kept. Camera-angle changes with given times (deadlift_05) become separate
parts; at most 3 parts per video (--max-clips 3), all with the video's subject ID.
squat_18: only the first rep 0-3 s (the 3-10 s held pose is not squat motion; not joined).
Fix (Rimsha 2026-11-20): deadlift_05 cut at the real camera cuts 7.70 / 14.40 / 20.13 s (frame
difference; the report's ~7.5 / 14 / 20.5 s were a few frames off), rebuilt with
  ... --write --only deadlift/new_deadlift_05_DeuKUSHCAqt deadlift/new_deadlift_11_DJ1po9nIsP4
(deadlift_11 is rebuilt too, from pose[0], before new_data_bake_selection.py re-applies tracks).
  python scripts/new_data_recut.py --clips data/metadata/new_clips_v3_motion.csv \
      --resolved data/metadata/new_videos_resolved_ig.csv --plan data/metadata/new_videos_plan_ig.csv \
      --meta data/metadata/video_metadata_new_v3.csv \
      --manual results/stage_4_new_data_v3/recut/manual_cuts.csv \
      --skeletons data/processed/skeletons_v2_new_v3 --clips-root data/processed/skeletons_v2_new_v3_clips \
      --out data/metadata/new_clips_v3.csv --report results/stage_4_new_data_v3/recut --keep-whole \
      --frames data/processed/frames_new_v3 --write
"""
import argparse
import importlib.util
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip  # noqa: E402

spec = importlib.util.spec_from_file_location("seg", REPO / "scripts/new_data_segments.py")
seg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seg)
TIME = re.compile(r"(\d+):(\d{2})")


def note_times(note):
    if not re.search(r"\b(start|star|from|form)\b", str(note).lower()):
        return None, None
    ts = [int(m) * 60 + int(s) for m, s in TIME.findall(str(note))]
    if not ts:
        return None, None
    return float(ts[0]), (float(ts[1]) if len(ts) > 1 else None)


def parse_windows(s):
    out = []
    for part in str(s).split(";"):
        part = part.strip()
        if part and part.lower() != "nan":
            a, b = part.split("-")
            out.append((float(a), float(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/metadata/new_clips.csv")
    ap.add_argument("--resolved", default="data/metadata/new_videos_resolved.csv")
    ap.add_argument("--plan", default="data/metadata/new_videos_plan.csv")
    ap.add_argument("--meta", default="data/metadata/video_metadata_new.csv")
    ap.add_argument("--manual", default="results/stage_4_new_data/recut/manual_cuts.csv")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2_new")
    ap.add_argument("--clips-root", default="data/processed/skeletons_v2_new_clips_v2")
    ap.add_argument("--out", default="data/metadata/new_clips_v2.csv")
    ap.add_argument("--report", default="results/stage_4_new_data/recut")
    ap.add_argument("--keep-whole", nargs="*", default=["N008"])
    ap.add_argument("--frames", default="data/processed/frames_new",
                    help="frames root (only for stub rows of videos without a motion clip)")
    ap.add_argument("--inner-len", type=float, default=2.0)
    ap.add_argument("--min-len", type=float, default=3.0)
    ap.add_argument("--max-clip", type=float, default=60.0)
    ap.add_argument("--max-clips", type=int, default=3)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--only", nargs="*", default=[],
                    help="with --write: rebuild only these source videos (their old clip folders "
                         "in --clips-root are removed first; the clips table is rewritten in full)")
    a = ap.parse_args()
    rep = REPO / a.report
    rep.mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(REPO / a.clips)
    plan = pd.read_csv(REPO / a.plan, encoding="utf-8-sig", dtype=str).fillna("")
    res = pd.read_csv(REPO / a.resolved).fillna("")
    res = res[res["include"].astype(str) == "True"].set_index("id")
    meta = pd.read_csv(REPO / a.meta)
    meta["video"] = meta["exercise"] + "/" + meta["video_name"]
    meta = meta.set_index("video")
    manual = pd.read_csv(REPO / a.manual, dtype=str).fillna("").set_index("video")
    notes = {}
    for r in plan.itertuples():
        s, e = note_times(r.notes)
        if s is not None and r.id in res.index:
            notes[r.id] = (s, e, r.notes.strip())

    # a reviewed cut also applies to a video the motion cut dropped (Instagram squat_21: the
    # shaky selfie at the end pushed the motion threshold above the reps); stub row = whole file
    stubs = []
    for vid, mr in manual.iterrows():
        if vid in set(clips["source_video"]) or not str(mr["keep_s"]).strip():
            continue
        rr, m = res.loc[mr["plan_id"]], meta.loc[vid]
        stubs.append({"name": vid, "class": m.exercise, "plan_id": mr["plan_id"],
                      "source_video": vid, "source_file": rr["file"],
                      "frames_dir": f"{a.frames}/{vid}",
                      "first_frame": 0, "last_frame": int(m.extracted_frame_count) - 1,
                      "start_s": float(m.first_frame) / float(m.effective_fps),
                      "end_s": (float(m.first_frame) + int(m.extracted_frame_count))
                      / float(m.effective_fps),
                      "frames": int(m.extracted_frame_count),
                      "effective_fps": float(m.effective_fps), "camera_view": rr["camera_view"],
                      "channel": rr["channel"], "channel_key": rr["channel_key"],
                      "variation": rr["variation"]})
    if stubs:
        print("reviewed cuts for videos without a motion clip:", [s["name"] for s in stubs])
        clips = pd.concat([clips, pd.DataFrame(stubs)], ignore_index=True)

    rows, note_tab = [], []
    for vid, grp in clips.groupby("source_video", sort=False):
        pid = grp["plan_id"].iloc[0]
        m = meta.loc[vid]
        fps, off = float(m.effective_fps), int(m.first_frame)
        T = int(m.extracted_frame_count)
        fr = lambda t: int(round(t * fps)) - off                       # file s -> frame
        if vid in manual.index:
            assert manual.loc[vid, "plan_id"] == pid
            wins = [(fr(x), fr(y)) for x, y in parse_windows(manual.loc[vid, "keep_s"])]
            rule = "reviewed cut"
            if pid in notes and wins:              # a note's start / end is never moved
                s_s, e_s, _ = notes[pid]
                assert all(w[0] >= fr(s_s) for w in wins) and wins[0][0] == fr(s_s), vid
                if e_s is not None:
                    assert wins[-1][1] == fr(e_s), vid
                rule = "note start + reviewed end"
        elif pid in notes and pid not in a.keep_whole:
            s_s, e_s, _ = notes[pid]
            wins = [(fr(s_s), T if e_s is None else fr(e_s))]
            rule = "note"
        elif pid in a.keep_whole:
            wins = [(0, T)]
            rule = "whole file (decision)"
        else:
            g = gate_clip(REPO / a.skeletons / vid, QualityConfig(), selection="pose0")
            card = ~g["present"]
            wins, rule = [], "motion + card trim"
            for r in grp.itertuples():
                s, e = int(r.first_frame), int(r.last_frame) + 1
                while s < e and card[s]:
                    s += 1
                while e > s and card[e - 1]:
                    e -= 1
                cur = s
                for r0, r1 in seg.runs(card[s:e]):
                    if (r1 - r0) / fps >= a.inner_len:
                        wins.append((cur, s + r0))
                        cur = s + r1
                wins.append((cur, e))
        assert all(0 <= s < e <= T for s, e in wins), (vid, wins, T)
        parts = []
        for s, e in wins:
            n = max(1, math.ceil((e - s) / fps / a.max_clip))
            b = np.linspace(s, e, n + 1).round().astype(int)
            parts += [(int(b[i]), int(b[i + 1])) for i in range(n)]
        parts = [p for p in parts if (p[1] - p[0]) / fps >= a.min_len]
        kept = sorted(sorted(parts, key=lambda t: t[1] - t[0], reverse=True)[:a.max_clips])
        base = grp.iloc[0]
        for k, (s, e) in enumerate(kept):
            rows.append({"name": vid + (f"_c{k + 1}" if len(kept) > 1 else ""),
                         **{c: base[c] for c in ["class", "plan_id", "source_video",
                                                 "source_file", "frames_dir"]},
                         "first_frame": s, "last_frame": e - 1,
                         "start_s": round((s + off) / fps, 2), "end_s": round((e + off) / fps, 2),
                         "frames": e - s,
                         **{c: base[c] for c in ["effective_fps", "camera_view", "channel",
                                                 "channel_key", "variation"]},
                         "cut_rule": rule})
        if pid in notes:
            note_tab.append({"plan_id": pid, "file": res.loc[pid, "file"], "note": notes[pid][2],
                             "cut_before_s": "; ".join(f"{r.start_s:.2f}-{r.end_s:.2f}"
                                                       for r in grp.itertuples()),
                             "frames_before": int(grp["frames"].sum()),
                             "cut_after_s": "; ".join(f"{(s + off) / fps:.2f}-{(e + off) / fps:.2f}"
                                                      for s, e in kept) or "dropped",
                             "frames_after": int(sum(e - s for s, e in kept)),
                             "file_s": round(float(m.orig_frame_count) / float(m.orig_fps), 2),
                             "rule": rule})
    new = pd.DataFrame(rows)
    pd.DataFrame(note_tab).to_csv(rep / "note_cuts.csv", index=False, encoding="utf-8")
    cmp = []
    for vid, o in clips.groupby("source_video", sort=False):
        n = new[new.source_video == vid]
        cmp.append({"plan_id": o["plan_id"].iloc[0], "video": vid,
                    "clips_before_s": "; ".join(f"{r.start_s:.2f}-{r.end_s:.2f}" for r in o.itertuples()),
                    "clips_after_s": "; ".join(f"{r.start_s:.2f}-{r.end_s:.2f}" for r in n.itertuples())
                    or "dropped",
                    "frames_before": int(o["frames"].sum()), "frames_after": int(n["frames"].sum()),
                    "rule": n["cut_rule"].iloc[0] if len(n) else "dropped",
                    "reason": manual.loc[vid, "reason"] if vid in manual.index else ""})
    cmp = pd.DataFrame(cmp)
    cmp["changed"] = cmp["clips_before_s"] != cmp["clips_after_s"]
    cmp.to_csv(rep / "clips_before_after.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print("NOTE CUTS:\n" + pd.DataFrame(note_tab).to_string(index=False))
    print("\nCHANGED:\n" + cmp[cmp.changed].drop(columns=["reason", "changed"]).to_string(index=False))
    print(f"\nclips {len(clips)} -> {len(new)}; frames {clips.frames.sum()} -> {new.frames.sum()}")
    if a.write:
        root = REPO / a.clips_root
        todo = new
        if a.only:                     # rebuild only these source videos' clip folders
            old = pd.read_csv(REPO / a.out)
            for n in old.loc[old.source_video.isin(a.only), "name"]:
                shutil.rmtree(root / n, ignore_errors=True)
            todo = new[new.source_video.isin(a.only)]
            print(f"--only: rebuilding {list(todo.name)}")
        elif root.exists() and any(root.rglob("*.json")):
            sys.exit(f"{root} exists; refusing to overwrite")
        for r in todo.itertuples():
            od = root / r.name
            od.mkdir(parents=True, exist_ok=True)
            src = REPO / a.skeletons / r.source_video
            for j, t in enumerate(range(r.first_frame, r.last_frame + 1)):
                f = src / f"frame_{t:06d}.json"
                if f.exists():
                    shutil.copyfile(f, od / f"frame_{j:06d}.json")
        new.to_csv(REPO / a.out, index=False, encoding="utf-8")
        print(f"wrote {a.out} and {root}")


if __name__ == "__main__":
    main()
