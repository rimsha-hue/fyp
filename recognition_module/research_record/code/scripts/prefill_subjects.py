"""Pre-fill data/metadata/subjects.csv as a DRAFT for manual review.

subject_id    = suggested group (scripts/suggest_subject_groups.py), after
                auto-merging consecutive segments of one source video, renumbered S001..
camera_view   = camera_view_hint (front_or_back / side / oblique), to be corrected
source_or_notes = watermarks/overlays seen in frames during Stage 0b-3 checks +
                known issues (data/metadata/known_issues.csv) + merge notes
check_me      = yes for low-confidence videos, groups in the top merge
                candidates, and adjacent clips that look alike but are not proven
                continuous; check_reason says why

Consecutive segment (auto-merge): same class, adjacent clip numbers, same
resolution and fps, and frame continuity >= 0.9 (last frame of one clip vs first
frame of the next, normalised 64x36 grey correlation). 11 of 11 pairs checked
by eye were true continuations (2026-10-24).

Never overwrites an existing subjects.csv.

  python scripts/prefill_subjects.py
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]

# seen on frames during the overlay / sheet checks (only clips actually viewed)
SEEN_NOTES = {
    "lat_pulldown/lat pulldown_6": "watermark wm_002",
    "lat_pulldown/lat pulldown_23": "watermark wm_002",
    "lat_pulldown/lat pulldown_24": "watermark wm_002",
    "lat_pulldown/lat pulldown_25": "watermark wm_002",
    "lat_pulldown/lat pulldown_41": "overlay '8 Form Mistakes LAT PULLDOWN'",
    "leg_raises/leg raises_8": "watermark wm_003",
    "leg_raises/leg raises_9": "watermark wm_003",
    "leg_raises/leg raises_10": "watermark wm_003",
    "leg_raises/leg raises_11": "watermark wm_003",
    "leg_raises/leg raises_13": "watermark wm_003",
    "decline_bench_press/dbp_1": "watermark wm_001",
    "barbell_biceps_curl/barbell biceps curl_13": "watermark yt_014",
    "push_up/push-up_54": "overlay EMOM",
    "deadlift/deadlift_28": "overlay 'BERAT RICHARD = 60 KG' (Indonesian); crowd/competition",
    "lateral_raise/lateral raise_6": "wall text LAQISTA GYM; bystanders",
    "bench_press/bench press_29": "photo inset 'Tyler Durden' in frame",
    "bench_press/bench press_38": "Indonesian caption",
    "squat/squat_11": "gym sign ATLANTIS",
    "squat/squat_12": "gym sign ATLANTIS",
    "romanian_deadlift/romanian deadlift_9": "gym sign ATLANTIS",
}


def num(video):
    m = re.search(r"_(\d+)$", video)
    return int(m.group(1)) if m else None


def grey(paths):
    for p in paths:
        im = cv2.imread(str(p))
        if im is not None:
            g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
            return (g - g.mean()) / (g.std() + 1e-6)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suggestions", default="data/metadata/subjects_suggestions.csv")
    ap.add_argument("--merge-candidates", default="results/stage_1_subjects/merge_candidates.csv")
    ap.add_argument("--embeddings", default="data/processed/cache_research/video_embeddings.npz")
    ap.add_argument("--video-meta", default="data/metadata/video_metadata.csv")
    ap.add_argument("--known-issues", default="data/metadata/known_issues.csv")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--out", default="data/metadata/subjects.csv")
    ap.add_argument("--evidence-out", default="results/stage_1_subjects/adjacent_pairs_evidence.csv")
    ap.add_argument("--continuity", type=float, default=0.9)
    ap.add_argument("--look-alike", type=float, default=0.9)
    ap.add_argument("--top-merges", type=int, default=60)
    ap.add_argument("--draft-stamp", default="results/stage_1_subjects/subjects_draft.sha256",
                    help="hash of the last draft written; the file may be replaced only "
                         "while it still matches (i.e. nobody has edited it)")
    a = ap.parse_args()
    out = REPO / a.out
    stamp = REPO / a.draft_stamp
    if out.exists():
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        if not (stamp.exists() and stamp.read_text(encoding="utf-8").strip() == h):
            sys.exit(f"{out} exists and is not an unedited draft; refusing to overwrite")
        print("replacing the unedited draft written earlier by this script")

    sug = pd.read_csv(REPO / a.suggestions, dtype=str).fillna("")
    sug["name"] = sug["class"] + "/" + sug["video"]
    z = np.load(REPO / a.embeddings, allow_pickle=True)
    names = list(z["names"])
    P = z["person"] / np.linalg.norm(z["person"], axis=1, keepdims=True)
    S = z["scene"] / np.linalg.norm(z["scene"], axis=1, keepdims=True)
    ix = {n: i for i, n in enumerate(names)}
    vm = pd.read_csv(REPO / a.video_meta)
    meta = {f"{r.exercise}/{r.video_name}": (r.width, r.height, r.orig_fps)
            for r in vm.itertuples()}
    fr = REPO / a.frames

    # ---- adjacent-pair evidence
    by_class = {}
    for n in names:
        k = num(n.split("/")[1])
        if k is not None:
            by_class.setdefault(n.split("/")[0], {})[k] = n
    ev = []
    for cls, d in by_class.items():
        for k in sorted(d):
            if k + 1 not in d:
                continue
            x, y = d[k], d[k + 1]
            fx, fy = sorted((fr / x).glob("*.jpg")), sorted((fr / y).glob("*.jpg"))
            c1 = (grey(fx[::-1]) * grey(fy)).mean()
            c2 = (grey(fy[::-1]) * grey(fx)).mean()
            ev.append({"class": cls, "a": x, "b": y,
                       "same_res_fps": meta.get(x) == meta.get(y),
                       "sim": round(float((P[ix[x]] @ P[ix[y]] + S[ix[x]] @ S[ix[y]]) / 2), 3),
                       "continuity": round(float(max(c1, c2)), 3)})
    ev = pd.DataFrame(ev)
    ev["auto_merge"] = ev["same_res_fps"] & (ev["continuity"] >= a.continuity)
    ev["look_alike_unproven"] = ev["same_res_fps"] & ~ev["auto_merge"] & (ev["sim"] >= a.look_alike)
    ev.to_csv(REPO / a.evidence_out, index=False, encoding="utf-8")

    # ---- groups + auto-merges (union-find over suggested groups)
    group = dict(zip(sug["name"], sug["suggested_subject_id"]))
    parent = {g: g for g in set(group.values()) if g}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    merge_note = {}
    for _, r in ev[ev["auto_merge"]].iterrows():
        ga, gb = group[r["a"]], group[r["b"]]
        if ga and gb:
            parent[find(ga)] = find(gb)
        merge_note.setdefault(r["a"], []).append(r["b"].split("/")[1])
        merge_note.setdefault(r["b"], []).append(r["a"].split("/")[1])
    sug["merged_group"] = [find(group[n]) if group[n] else "" for n in sug["name"]]

    # ---- renumber S001.. in order of first appearance (class, clip number)
    sug["_num"] = sug["video"].map(lambda v: num(v) if num(v) is not None else 10 ** 6)
    sug = sug.sort_values(["class", "_num", "video"]).reset_index(drop=True)
    sid, k = {}, 0
    ids = []
    for g in sug["merged_group"]:
        if not g:                                   # no frames (dbp_4): own id
            k += 1
            ids.append(f"S{k:03d}")
            continue
        if g not in sid:
            k += 1
            sid[g] = f"S{k:03d}"
        ids.append(sid[g])
    sug["subject_id"] = ids

    # ---- notes
    known = pd.read_csv(REPO / a.known_issues)
    known_note = {}
    for _, r in known.iterrows():
        if r["flag"] in ("split_screen",):
            known_note.setdefault(f"{r['class']}/{r['video']}", []).append("split screen")
    notes = []
    for _, r in sug.iterrows():
        n, parts = r["name"], []
        if n in SEEN_NOTES:
            parts.append(SEEN_NOTES[n])
        parts += known_note.get(n, [])
        if n == "decline_bench_press/dbp_4":
            parts.append("video unreadable (no frames)")
        if n == "bench_press/bench press_12":
            parts.append("truncated (27 of 150 frames)")
        if n in merge_note:
            parts.append("same source video as " + ", ".join(sorted(set(merge_note[n]))))
        notes.append("; ".join(parts))
    sug["source_or_notes"] = notes
    sug["camera_view"] = sug["camera_view_hint"]

    # ---- check_me
    mc = pd.read_csv(REPO / a.merge_candidates).head(a.top_merges)
    in_top_merge = set(mc["group_a"]) | set(mc["group_b"])
    unproven = set(ev.loc[ev["look_alike_unproven"], "a"]) | set(ev.loc[ev["look_alike_unproven"], "b"])
    reasons = []
    for _, r in sug.iterrows():
        why = []
        if r["confidence"] == "low":
            single = r["group_size"] != "" and float(r["group_size"]) == 1
            why.append("single video" if single else "weak group membership")
        if r["suggested_subject_id"] in in_top_merge:
            why.append("group may be the same person as another group (merge_sheets)")
        if r["name"] in unproven:
            why.append("looks like neighbouring clip but not proven continuous")
        if r["name"] == "decline_bench_press/dbp_4":
            why.append("no frames (ID only for completeness)")
        reasons.append("; ".join(why))
    sug["check_reason"] = reasons
    sug["check_me"] = np.where(sug["check_reason"] != "", "yes", "")

    cols = ["class", "video", "subject_id", "camera_view", "source_or_notes", "check_me",
            "check_reason", "suggested_subject_id", "camera_view_hint"]
    sug[cols].to_csv(out, index=False, encoding="utf-8")
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(hashlib.sha256(out.read_bytes()).hexdigest() + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(sug)} rows, {sug['subject_id'].nunique()} subject ids, "
          f"check_me = yes for {int((sug['check_me'] == 'yes').sum())} rows")
    print(f"auto-merged pairs: {int(ev['auto_merge'].sum())}; groups before/after: "
          f"{len(parent)} / {len({find(g) for g in parent})}")


if __name__ == "__main__":
    main()
