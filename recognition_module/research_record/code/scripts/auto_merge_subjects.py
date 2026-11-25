"""Conservative automatic subjects.csv: merge draft subject IDs (prefer over-merging).

Starts from the unedited prefill draft (data/metadata/subjects.csv must still match
results/stage_1_subjects/subjects_draft.sha256), backs it up to
data/metadata/subjects_draft_backup.csv, then merges draft IDs (union-find) when ANY
rule fires. Thresholds are fixed here, before looking at any split:

  R0 source  same source video (consecutive segments) - already merged in the draft
  R1 sheet   group pair on a merge sheet (results/stage_1_subjects/merge_sheets/) with
             group-average similarity >= 0.77 (all 60 sheet pairs); only videos of the
             SAME class in the two groups are linked
  R2 nn1     a video and its most similar video, nn1_sim >= 0.80 (the clustering cut;
             5% of proven same-source pairs lie below 0.896, so 0.80 over-merges);
             SAME class only
  (--cross-class-merges restores the first version, where R1/R2 linked any classes;
   that chained different exercises into a few large IDs, see the Stage 1b README)
  R3 adjacent  neighbouring clip numbers in one class, background/clothes similarity
             >= 0.80, whatever the camera view, resolution or fps
  R4 channel same class and same watermark / gym sign / wall text in source_or_notes

New IDs are A001.. (in order of first clip); draft_subject_id keeps the old one,
merge_reason lists the rules that touched the ID. check_me is cleared.
Every merge edge is written to the log. Refuses to overwrite anything it did not make.

  python scripts/auto_merge_subjects.py
"""
import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
T_SHEET, T_NN1, T_ADJ = 0.77, 0.80, 0.80
CHANNEL = re.compile(r"(watermark|gym sign|wall text) ([A-Za-z0-9]+)")
VIEWS = {"front_or_back", "side", "oblique", ""}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="data/metadata/subjects.csv")
    ap.add_argument("--backup", default="data/metadata/subjects_draft_backup.csv")
    ap.add_argument("--draft-stamp", default="results/stage_1_subjects/subjects_draft.sha256")
    ap.add_argument("--auto-stamp", default="results/stage_1b_class_subset/subjects_auto.sha256")
    ap.add_argument("--suggestions", default="data/metadata/subjects_suggestions.csv")
    ap.add_argument("--merge-sheets", default="results/stage_1_subjects/merge_sheets")
    ap.add_argument("--merge-candidates", default="results/stage_1_subjects/merge_candidates.csv")
    ap.add_argument("--adjacent", default="results/stage_1_subjects/adjacent_pairs_evidence.csv")
    ap.add_argument("--video-meta", default="data/metadata/video_metadata.csv")
    ap.add_argument("--log", default="results/stage_1b_class_subset/auto_merge_log.csv")
    ap.add_argument("--cross-class-merges", action="store_true",
                    help="R1/R2 may link different classes (first version)")
    a = ap.parse_args()
    cls_of = lambda n: n.split("/")[0]  # noqa: E731
    subj, backup = REPO / a.subjects, REPO / a.backup
    draft_hash = (REPO / a.draft_stamp).read_text(encoding="utf-8").strip()
    auto_stamp = REPO / a.auto_stamp

    # ---- safety: only start from the unedited draft; keep a backup of it
    cur = sha(subj)
    if cur == draft_hash:
        if backup.exists() and sha(backup) != draft_hash:
            sys.exit(f"{backup} exists and is not the draft; refusing")
        if not backup.exists():
            shutil.copyfile(subj, backup)
            print(f"backup: {backup}")
    elif auto_stamp.exists() and auto_stamp.read_text(encoding="utf-8").strip() == cur:
        print("subjects.csv is an unedited earlier auto version; rebuilding from the backup")
    else:
        sys.exit(f"{subj} is neither the unedited draft nor an unedited auto version "
                 f"(hand edits?); refusing to overwrite")
    if sha(backup) != draft_hash:
        sys.exit("backup does not match the draft stamp")

    sub = pd.read_csv(backup, dtype=str, encoding="utf-8-sig").fillna("")
    sub["name"] = sub["class"] + "/" + sub["video"]
    sid = dict(zip(sub["name"], sub["subject_id"]))
    sug = pd.read_csv(REPO / a.suggestions, dtype=str).fillna("")
    sug["name"] = sug["class"] + "/" + sug["video"]
    grp_videos = sug[sug["suggested_subject_id"] != ""].groupby("suggested_subject_id")["name"] \
        .apply(list).to_dict()

    parent = {x: x for x in sub["subject_id"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    log = []

    def edge(rule, x, y, sim, why):
        a_, b_ = sid[x], sid[y]
        if a_ == b_:
            return
        log.append({"rule": rule, "a": x, "b": y, "draft_a": a_, "draft_b": b_,
                    "sim": sim, "detail": why, "new_link": find(a_) != find(b_)})
        parent[find(a_)] = find(b_)

    # R0 is in the draft ids already (count for the report)
    n_source = int(sub["source_or_notes"].str.contains("same source video").sum())

    # R1 merge-sheet pairs
    mc = pd.read_csv(REPO / a.merge_candidates).set_index(["group_a", "group_b"])
    for f in sorted((REPO / a.merge_sheets).glob("M*.jpg")):
        _, ga, gb = f.stem.split("_")
        s = float(mc.loc[(ga, gb), "avg_sim"])
        if s >= T_SHEET:
            va, vb = grp_videos[ga], grp_videos[gb]
            for x in va:
                for y in vb:
                    if a.cross_class_merges or cls_of(x) == cls_of(y):
                        edge("R1_sheet", x, y, s, f.name)

    # R2 nn1
    for r in sug.itertuples():
        if r.nn1 and float(r.nn1_sim) >= T_NN1 and \
                (a.cross_class_merges or cls_of(r.name) == cls_of(r.nn1)):
            edge("R2_nn1", r.name, r.nn1, float(r.nn1_sim), "")

    # R3 adjacent clip numbers, any camera view
    adj = pd.read_csv(REPO / a.adjacent)
    for r in adj.itertuples():
        if r.sim >= T_ADJ:
            edge("R3_adjacent", r.a, r.b, r.sim,
                 f"same_res_fps={r.same_res_fps}; continuity={r.continuity}")

    # R4 same class + same channel / gym marker
    chan = {}
    for r in sub.itertuples():
        for kind, tok in CHANNEL.findall(r.source_or_notes):
            chan.setdefault((r[1], f"{kind} {tok}"), []).append(r.name)
    for (cls, tok), names in chan.items():
        for n in names[1:]:
            edge("R4_channel", names[0], n, "", tok)

    # ---- new ids A001.. in order of first clip (draft rows are sorted by class, clip)
    root_of = {x: find(x) for x in parent}
    new, k = {}, 0
    for x in sub["subject_id"]:
        r = root_of[x]
        if r not in new:
            k += 1
            new[r] = f"A{k:03d}"
    rules_of = {}
    for e in log:
        rules_of.setdefault(new[root_of[e["draft_a"]]], set()).add(e["rule"])
    has_source = set(sub.loc[sub["source_or_notes"].str.contains("same source video"),
                             "subject_id"].map(lambda x: new[root_of[x]]))
    out = sub.drop(columns="name").copy()
    out["draft_subject_id"] = sub["subject_id"]
    out["subject_id"] = [new[root_of[x]] for x in sub["subject_id"]]
    out["check_me"] = ""
    out["merge_reason"] = [";".join(sorted(rules_of.get(i, set())
                                           | ({"R0_source"} if i in has_source else set())))
                           for i in out["subject_id"]]

    # ---- validate
    vm = pd.read_csv(REPO / a.video_meta)
    vm_names = set(vm["exercise"] + "/" + vm["video_name"])
    problems = []
    if len(out) != len(sub) or out.duplicated(["class", "video"]).any():
        problems.append("row count changed or duplicate (class, video)")
    if (out["subject_id"] == "").any():
        problems.append("blank subject_id")
    missing = set(sub["name"]) - vm_names
    if missing:
        problems.append(f"{len(missing)} rows not in video_metadata: {sorted(missing)[:5]}")
    bad_view = set(out["camera_view"]) - VIEWS
    if bad_view:
        problems.append(f"unknown camera_view values {bad_view}")
    # every draft group must stay whole (merging only)
    if (out.groupby("draft_subject_id")["subject_id"].nunique() > 1).any():
        problems.append("a draft ID was split")
    if problems:
        sys.exit("validation failed: " + " | ".join(problems))

    cols = ["class", "video", "subject_id", "camera_view", "source_or_notes", "check_me",
            "check_reason", "suggested_subject_id", "camera_view_hint", "draft_subject_id",
            "merge_reason"]
    out[cols].to_csv(subj, index=False, encoding="utf-8")
    auto_stamp.parent.mkdir(parents=True, exist_ok=True)
    auto_stamp.write_text(sha(subj) + "\n", encoding="utf-8")
    lg = pd.DataFrame(log)
    lg.to_csv(REPO / a.log, index=False, encoding="utf-8")
    print(f"wrote {subj}: {len(out)} rows; draft IDs {sub['subject_id'].nunique()} -> "
          f"{out['subject_id'].nunique()} (R0 source-video rows: {n_source})")
    print("merge edges that joined two IDs, per rule:",
          lg[lg["new_link"]].groupby("rule").size().to_dict() if len(lg) else {})
    print(f"validation ok; log -> {REPO / a.log}")


if __name__ == "__main__":
    main()
