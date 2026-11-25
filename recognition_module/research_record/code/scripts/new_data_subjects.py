"""Step 3c: subject IDs + leakage check for the new clips (training only).

Similarity = the Stage 1 method (scripts/suggest_subject_groups.py): ImageNet ResNet-50
features of the person crop and of the full frame, 6 posed frames per video,
sim = mean of the two cosines. New SOURCE videos are compared with every clip of the
10-class split (test and dev). Rules, fixed before running (2026-11-11):
  test person : sim >= --same (0.80, the Stage 1 same-person cut) to a TEST clip, or
                the channel name matches a watermark/gym-sign note of a test clip
                -> the whole channel is EXCLUDED (same channel = same person)
  dev person  : otherwise sim >= --same to a DEV clip, or a watermark match
                -> the channel gets that dev subject's ID (the most similar one)
  otherwise   : a new ID per channel, N001, N002, ... (order of first appearance)
The test set and split.json are not changed (test_sha256 re-checked).

--identity CSV (source_video, person, evidence; reviewed by eye) replaces "same channel =
same person" for the listed videos (a channel such as yt_025 has several presenters):
the dev-person rule is then applied per PERSON (a video gets a dev ID only if a video of
the same person matched), and listed persons that match nobody get new IDs numbered
after all channel-level IDs (so the existing N numbers do not move). The test rule stays
channel-level (conservative). Default: no file = the original channel rule.

Instagram batch (2026-11-20): identity = the person labels of the verdict report (P/L/S;
deadlift_02 = deadlift_12, squat_10 = squat_11 conservatively), given as the "channel";
max 2 source videos per person; parts of one video share its ID. New IDs continue the N
numbers (--id-start 28; N001-N027 = the YouTube batch). A new person matching a TEST person
means STOP and ask Rimsha (the script still excludes the channel, as before).
  python scripts/new_data_subjects.py --clips data/metadata/new_clips_v3.csv \
      --resolved data/metadata/new_videos_resolved_ig.csv \
      --skeletons data/processed/skeletons_v2_new_v3 \
      --clips-root data/processed/skeletons_v2_new_v3_clips --frames data/processed/frames_new_v3 \
      --new-emb data/processed/cache_research/video_embeddings_new_v3.npz \
      --out-dir results/stage_4_new_data_v3 --id-start 28 \
      --backup-current data/metadata/subjects_before_ig.csv
  re-run after the deadlift_05 re-cut / deadlift_11 tracks exception (no new backup):
      same arguments without --backup-current, plus
      --tracks-baked deadlift/new_deadlift_11_DJ1po9nIsP4

Writes
  data/metadata/subjects.csv            (APPENDS the new clips: every existing row is kept
                                         (Kaggle, earlier new_ batches) except rows of the
                                         clips written now, which are replaced (re-run safe).
                                         Fixed 2026-11-20: it used to rebuild from
                                         subjects_before_new_data.csv and drop all new_ rows.)
  results/stage_4_new_data/leakage_check.csv     one row per new source video
  results/stage_4_new_data/extra_train_manifest.csv  clips usable for --extra-train
  results/stage_4_new_data/extra_train_summary.json  before/after counts, checks

  python scripts/new_data_subjects.py
"""
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip  # noqa: E402
from src.research.split import ValidityRule, split_test_sha256  # noqa: E402

spec = importlib.util.spec_from_file_location("ssg", REPO / "scripts/suggest_subject_groups.py")
ssg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ssg)

WM = re.compile(r"(watermark|gym sign|wall text) ([A-Za-z0-9]+)")


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/metadata/new_clips.csv")
    ap.add_argument("--resolved", default="data/metadata/new_videos_resolved.csv")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2_new")
    ap.add_argument("--clips-root", default="data/processed/skeletons_v2_new_clips")
    ap.add_argument("--frames", default="data/processed/frames_new")
    ap.add_argument("--kaggle-emb", default="data/processed/cache_research/video_embeddings.npz")
    ap.add_argument("--new-emb", default="data/processed/cache_research/video_embeddings_new.npz")
    ap.add_argument("--subjects", default="data/metadata/subjects.csv")
    ap.add_argument("--backup", default="data/metadata/subjects_before_new_data.csv")
    ap.add_argument("--manifest", default="results/stage_1b_class_subset/split/manifest.csv")
    ap.add_argument("--split", default="results/stage_1b_class_subset/split/split.json")
    ap.add_argument("--out-dir", default="results/stage_4_new_data")
    ap.add_argument("--same", type=float, default=0.80)
    ap.add_argument("--identity", default="", help="reviewed person per source video")
    ap.add_argument("--backup-current", default="",
                    help="copy the current subjects.csv here before rewriting it")
    ap.add_argument("--tracks-baked", nargs="*", default=[],
                    help="source videos whose clips carry the tracked person "
                         "(new_data_bake_selection.py); recorded in the manifest")
    ap.add_argument("--id-start", type=int, default=1,
                    help="first number of new IDs (N<id-start>, ...); 28 for the Instagram batch")
    a = ap.parse_args()
    out = REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(REPO / a.clips).fillna("")
    split = json.loads((REPO / a.split).read_text(encoding="utf-8"))
    test_hash = split_test_sha256(split)
    assert test_hash == split["test_sha256"], "split.json test hash does not match its list"
    man = pd.read_csv(REPO / a.manifest, dtype={"subject_id": str}).fillna("").set_index("name")
    test = set(split["test"])
    dev = {n for f in split["folds"] for n in f["val"]}
    split_names = sorted(test | dev)

    # ---- embeddings (same method as Stage 1)
    videos = sorted(clips["source_video"].unique())
    cache = REPO / a.new_emb
    zc = np.load(cache, allow_pickle=True) if cache.exists() else None
    if zc is not None and set(videos) <= set(zc["names"]):     # same videos (or a subset)
        ci = [list(zc["names"]).index(v) for v in videos]
        Pn, Sn = zc["person"][ci], zc["scene"][ci]
    else:
        Pn, Sn, _ = ssg.embed_all(videos, REPO / a.skeletons, REPO / a.frames, 6)
        np.savez_compressed(cache, names=np.array(videos), person=Pn, scene=Sn)
    zk = np.load(REPO / a.kaggle_emb, allow_pickle=True)
    kn = list(zk["names"])
    idx = [kn.index(n) for n in split_names]
    Pk, Sk = l2n(zk["person"][idx]), l2n(zk["scene"][idx])
    Pn, Sn = l2n(Pn), l2n(Sn)
    S = (Pn @ Pk.T + Sn @ Sk.T) / 2                       # (new videos, split clips)

    # ---- watermark notes of split clips
    wm = {}
    for n in split_names:
        for _, tok in WM.findall(str(man.loc[n, "source_or_notes"])):
            wm.setdefault(norm(tok), set()).add(n)

    vid_rows = []
    chan_of = dict(zip(clips["source_video"], clips["channel_key"]))
    chname = dict(zip(clips["source_video"], clips["channel"]))
    for i, v in enumerate(videos):
        st = np.array([n in test for n in split_names])
        ti, di = np.argmax(np.where(st, S[i], -9)), np.argmax(np.where(~st, S[i], -9))
        wm_hits = [n for tok, ns in wm.items() if tok and (tok in norm(chname[v]) or
                                                          norm(chname[v]) in tok) for n in ns]
        vid_rows.append({
            "source_video": v, "channel": chname[v], "channel_key": chan_of[v],
            "test_max_sim": round(float(S[i][ti]), 3), "test_clip": split_names[ti],
            "test_subject": man.loc[split_names[ti], "subject_id"],
            "dev_max_sim": round(float(S[i][di]), 3), "dev_clip": split_names[di],
            "dev_subject": man.loc[split_names[di], "subject_id"],
            "watermark_test": ";".join(n for n in wm_hits if n in test),
            "watermark_dev": ";".join(n for n in wm_hits if n in dev)})
    vr = pd.DataFrame(vid_rows)
    vr["may_be_test"] = (vr["test_max_sim"] >= a.same) | (vr["watermark_test"] != "")
    vr["may_be_dev"] = (vr["dev_max_sim"] >= a.same) | (vr["watermark_dev"] != "")

    # ---- person key: the channel, unless the reviewed identity table says otherwise
    ident = {}
    if a.identity:
        idt = pd.read_csv(REPO / a.identity).fillna("")
        assert set(idt["source_video"]) <= set(videos), "identity rows for unknown videos"
        ident = dict(zip(idt["source_video"], idt["person"]))
    vr["person"] = [ident.get(v, ck) for v, ck in zip(vr["source_video"], vr["channel_key"])]
    test_ch = set(vr.loc[vr["may_be_test"], "channel_key"])      # test rule: channel-level

    # ---- person-level decision (person = channel without --identity)
    decision, sid, k = {}, {}, a.id_start - 1
    order = list(dict.fromkeys(vr["person"]))
    order = [p for p in order if p not in ident.values()] + \
        [p for p in order if p in ident.values()]               # keep old N numbers
    for pk in order:
        g = vr[vr["person"] == pk]
        if set(g["channel_key"]) & test_ch:
            decision[pk] = "excluded: may be a test person"
            continue
        if g["may_be_dev"].any():
            gd = g[g["may_be_dev"]]
            best = gd.sort_values("dev_max_sim", ascending=False).iloc[0]
            wmd = [w for w in gd["watermark_dev"] if w]
            sid[pk] = best["dev_subject"] if best["dev_max_sim"] >= a.same else \
                man.loc[wmd[0].split(";")[0], "subject_id"]
            decision[pk] = f"dev person {sid[pk]}"
            continue
        k += 1
        sid[pk] = f"N{k:03d}"
        decision[pk] = "new ID"
    vr["decision"] = vr["person"].map(decision)
    vr["subject_id"] = vr["person"].map(sid).fillna("")
    vr.to_csv(out / "leakage_check.csv", index=False, encoding="utf-8")

    # ---- clip table with IDs + audit (no-pose, multi-person, gate-rejected)
    clips["subject_id"] = clips["source_video"].map(dict(zip(vr.source_video, vr.subject_id)))
    clips["decision"] = clips["source_video"].map(dict(zip(vr.source_video, vr.decision)))
    cfg = QualityConfig()
    aud = []
    for c in clips.itertuples():
        g = gate_clip(REPO / a.clips_root / c.name, cfg, selection="pose0")
        p, ok = g["present"], g["ok"]
        assert len(p) == c.frames, f"{c.name}: {len(p)} skeleton frames vs {c.frames}"
        aud.append({"no_pose": int((~p).sum()),
                    "no_pose_pct": round(100 * (~p).mean(), 2),
                    "multi_person": int((g["n_candidates"] > 1).sum()),
                    "gate_rejected_pct": round(100 * (p & ~ok).sum() / max(p.sum(), 1), 2)})
    clips = pd.concat([clips, pd.DataFrame(aud)], axis=1)
    rule = ValidityRule()
    clips["valid"] = (clips["no_pose_pct"] <= rule.max_missing_pct) & \
        (clips["frames"] >= rule.min_frames)
    use = clips[(clips["subject_id"] != "") & clips["valid"]].copy()
    use["flags"] = ""
    use["selection"] = "pose0"
    tr = use["source_video"].isin(a.tracks_baked)
    use.loc[tr, "selection"] = "tracks (baked)"
    use.loc[tr, "flags"] = "manual per-clip exception: tracked person stored as pose[0] " \
                           "(bystander under pose[0] in ~6.5% of frames)"
    use.to_csv(out / "extra_train_manifest.csv", index=False, encoding="utf-8")

    # ---- append to subjects.csv (backup first)
    subj, bk = REPO / a.subjects, REPO / a.backup
    if a.backup_current:
        dst = REPO / a.backup_current
        assert not dst.exists(), f"{dst} exists"
        shutil.copyfile(subj, dst)
    if not bk.exists():                       # first-ever run: keep the pre-new-data copy
        shutil.copyfile(subj, bk)
    base = pd.read_csv(subj, dtype=str).fillna("")
    n_before = len(base)
    if "data_source" not in base:
        base["data_source"] = "kaggle"
    add = pd.DataFrame({"class": use["class"], "video": use["name"].str.split("/").str[1],
                        "subject_id": use["subject_id"], "camera_view": use["camera_view"],
                        "source_or_notes": "new data " + use["plan_id"] + "; " + use["channel"]
                        + "; " + use["variation"] + "; " + use["decision"],
                        "data_source": "new_extra_train"})
    key = base["class"] + "/" + base["video"]
    replaced = key.isin(set(add["class"] + "/" + add["video"]))
    base = base[~replaced]
    full = pd.concat([base, add], ignore_index=True).fillna("")
    assert not full.duplicated(["class", "video"]).any(), "duplicate (class, video)"
    full.to_csv(subj, index=False, encoding="utf-8")
    print(f"subjects.csv: {n_before} rows before, {int(replaced.sum())} replaced, "
          f"{len(add)} added -> {len(full)} rows")

    # ---- checks + before/after
    test_ids = {man.loc[n, "subject_id"] for n in test}
    assert not (set(use["subject_id"]) & test_ids), "a new clip carries a test subject ID"
    assert not (set(use["name"]) & set(man.index)), "name collision with Kaggle clips"
    assert split_test_sha256(json.loads((REPO / a.split).read_text(encoding="utf-8"))) == test_hash
    per_fold = []
    for kf, f in enumerate(split["folds"]):
        val_ids = {man.loc[n, "subject_id"] for n in f["val"]}
        drop = use[use["subject_id"].isin(val_ids)]
        per_fold.append({"fold": kf, "extra_clips": int(len(use) - len(drop)),
                         "dropped_same_person_in_val": drop["name"].tolist()})
    devm = man.loc[sorted(dev)]
    before = devm.groupby("class").agg(clips=("subject_id", "size"),
                                       ids=("subject_id", "nunique"))
    both = pd.concat([devm[["class", "subject_id"]], use[["class", "subject_id"]]])
    after = both.groupby("class").agg(clips=("subject_id", "size"), ids=("subject_id", "nunique"))
    tab = before.join(after, lsuffix="_before", rsuffix="_after")
    tab["new_clips"] = tab["clips_after"] - tab["clips_before"]
    tab.loc["TOTAL"] = [len(devm), devm.subject_id.nunique(), len(both),
                        both.subject_id.nunique(), len(use)]
    tab.to_csv(out / "clips_ids_before_after.csv", encoding="utf-8")
    summary = {"same_threshold": a.same, "test_sha256": test_hash, "test_unchanged": True,
               "new_source_videos": len(videos),
               "excluded_test_persons": sorted({c for c, d in decision.items()
                                                if d.startswith("excluded")}),
               "dev_matched_persons": {c: d for c, d in decision.items()
                                       if d.startswith("dev")},
               "identity_table": a.identity, "clips_table": a.clips,
               "clips_root": a.clips_root,
               "clips_total": len(clips), "clips_invalid": clips.loc[~clips.valid, "name"].tolist(),
               "clips_extra_train": len(use), "per_fold": per_fold}
    (out / "extra_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 50)
    print(vr[["source_video", "channel", "test_max_sim", "test_subject", "dev_max_sim",
              "dev_subject", "watermark_test", "watermark_dev", "decision", "subject_id"]]
          .to_string(index=False))
    print("\n" + tab.to_string())
    print(json.dumps({k: v for k, v in summary.items() if k != "per_fold"}, indent=1))
    for pf in per_fold:
        print(pf)


if __name__ == "__main__":
    main()
