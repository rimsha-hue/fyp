"""Step 3a: resolve the new-video plan into one row per source video, applying
Rimsha's decisions of 2026-11-11 (recorded here, nothing is changed silently).

Inputs: data/metadata/new_videos_plan.csv (copy of her plan, unchanged),
data/metadata/new_videos_channels.csv (YouTube oEmbed channel per URL),
results/stage_4_new_data/check/videos.csv (Step 1 check).

Decisions:
- N046 -> yt_025_source, N026 -> yt_021_source
- repeated rows N022 and N061 removed; N021 (identical file to N018) dropped
- tricep_vbar_side_01 (second "N023") gets the new id N062
- camera_view from the plan column, not from file names
- N008: whole file used (12.97 s; the note's 0:56-1:58 lies outside the file)
- dropped as unusable: N002, N043, N042, N010 (CGI), N003, N005;
  N007 squat_smith_side_01 kept only for full-body segments (decided in Step 3b)
- excluded as duplicates of Kaggle clips: N009 (= curl_45, dev), N045 (= chest fly_22,
  dev), N051 (= leg raises_7, TEST)
- identity: the channel of the URL (author_url); where the plan's person differs, the URL
  wins and the row is flagged. Same channel = same person. yt_023 (N029) is merged
  with yt_023 (N030): his video ends with that channel's logo.

  python scripts/new_data_resolve.py

Instagram batch, Rimsha's decisions of 2026-11-20 (ids I001-I043; plan
data/metadata/new_videos_plan_ig.csv, person table data/metadata/new_videos_channels_ig.csv):
- keep ALL clips, also the ones the verdict report marks "drop" (deadlift_11 crowd, squat_20
  head cut off): crowds, passers-by and cut-off bodies are real-gym noise
- I043 front_raise_06 is a front raise -> excluded from all 3 classes (Rimsha removed the file
  herself); the remaining ig_017_source (I018) is a lateral raise (side
  view, confirmed by Rimsha although the side view makes it look like a front raise)
- I039 squat_18: the 3-10 s held pose is not squat motion -> only the first rep 0-3 s kept
  (reviewed cut in new_data_recut.py; segments are not joined)
- variants: lateral_raise 01-02 seated dumbbell, 04 cable, 03/05-09 standing dumbbell (06 side
  view); squat 01-07 barbell back squat, 08-14 and 17 goblet, 15/16/18-21 bodyweight;
  deadlift all barbell conventional (no RDL: romanian_deadlift is its own class; an RDL would
  be flagged and left out)
- identity: Instagram has no channel oEmbed; the person label of the verdict report (P/L/S
  numbers) is the "channel". deadlift_02 = deadlift_12 (P2); squat_10 / squat_11 maybe the
  same person -> one label S10 (conservative). Max 2 source videos per person; parts cut
  from one video share its subject ID (at most 3 parts per video).
  python scripts/new_data_resolve.py --plan data/metadata/new_videos_plan_ig.csv \
      --channels data/metadata/new_videos_channels_ig.csv \
      --check results/stage_4_new_data_v3/check/videos.csv \
      --out data/metadata/new_videos_resolved_ig.csv
"""
import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FILE_FIX = {"N046": "yt_025_source", "N026": "yt_021_source"}
REMOVE_ROWS = {"N022": "repeated row (same file as N020)",
               "N061": "repeated row (same file as N060)"}
DROP = {"N021": "identical file to N018 (tricep_bar_side_01)",
        "N002": "Rimsha: unusable (close-up of face/hands, no squat visible)",
        "N043": "Rimsha: unusable (person out of frame)",
        "N042": "Rimsha: unusable (person mostly below the frame)",
        "N010": "Rimsha: CGI animation, not real footage",
        "N003": "Rimsha: legs cut off",
        "N005": "Rimsha: legs cut off",
        "N009": "duplicate of Kaggle barbell biceps curl_45 (dev, fold 4 val)",
        "N045": "duplicate of Kaggle chest fly machine_22 (dev, fold 4 val)",
        "N051": "duplicate of Kaggle leg raises_7 (TEST set)",
        "I043": "Rimsha 2026-11-20: front raise, not a lateral raise (she removed the file; "
                "lateral_raise_06_DdEy6JeCJ_7 = I018 is a lateral raise, side view, confirmed)"}
NEW_ID = {"yt_019_source": "N062"}
CHANNEL_MERGE = {"<url removed>":
                 "<url removed>"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="data/metadata/new_videos_plan.csv")
    ap.add_argument("--channels", default="data/metadata/new_videos_channels.csv")
    ap.add_argument("--check", default="results/stage_4_new_data/check/videos.csv")
    ap.add_argument("--out", default="data/metadata/new_videos_resolved.csv")
    a = ap.parse_args()
    plan = pd.read_csv(REPO / a.plan, encoding="utf-8-sig", dtype=str).fillna("")
    plan = plan.apply(lambda c: c.str.strip())
    plan = plan[plan["id"] != ""].copy()
    ch = pd.read_csv(REPO / a.channels, dtype=str).fillna("")
    chk = pd.read_csv(REPO / a.check)
    file_of = {Path(f).name: f for f in chk["file"]}

    plan["row_key"] = plan["id"] + "|" + plan["file_name"]
    ch["row_key"] = ch["id"] + "|" + ch["file_name"]
    plan = plan.merge(ch[["row_key", "yt_channel", "yt_channel_url"]], on="row_key", how="left")
    for i, f in FILE_FIX.items():
        plan.loc[plan["id"] == i, "file_name"] = f
    for f, i in NEW_ID.items():
        plan.loc[plan["file_name"] == f, "id"] = i
    out = []
    for r in plan.itertuples():
        include, why = True, ""
        if r.id in REMOVE_ROWS:
            include, why = False, REMOVE_ROWS[r.id]
        elif r.id in DROP:
            include, why = False, DROP[r.id]
        elif r.file_name not in file_of:
            include, why = False, "no file"
        key = CHANNEL_MERGE.get(r.yt_channel_url, r.yt_channel_url)
        flag = []
        pn = r.person_or_channel.lower().replace("-", "").replace(" ", "")
        cn = str(r.yt_channel).lower().replace("-", "").replace(" ", "")
        if r.person_or_channel and pn not in cn and cn not in pn:
            flag.append(f"plan person '{r.person_or_channel}' differs from URL channel "
                        f"'{r.yt_channel}' (URL used)")
        if not r.person_or_channel:
            flag.append(f"person empty in plan; URL channel '{r.yt_channel}' used")
        if r.yt_channel_url in CHANNEL_MERGE:
            flag.append(f"channel merged with {CHANNEL_MERGE[r.yt_channel_url]}")
        out.append({"id": r.id, "file": file_of.get(r.file_name, ""), "file_name": r.file_name,
                    "class": r.exercise, "variation": r.variation,
                    "camera_view": r.camera_view, "channel": r.yt_channel,
                    "channel_key": key, "plan_person": r.person_or_channel,
                    "source_url": r.source_url, "notes": r.notes, "include": include,
                    "exclude_reason": why, "identity_flags": "; ".join(flag)})
    df = pd.DataFrame(out)
    dup = df[df["include"]].duplicated("file", keep=False)
    if dup.any():
        raise SystemExit(f"an included file has two rows: {df[df['include']][dup]}")
    df.to_csv(REPO / a.out, index=False, encoding="utf-8")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 70)
    print(f"{len(df)} rows; included {int(df.include.sum())}")
    print(df[~df.include][["id", "file_name", "exclude_reason"]].to_string(index=False))
    print(df[df.identity_flags != ""][["id", "file_name", "identity_flags"]].to_string(index=False))
    print(df[df.include].groupby("class").size().to_string())


if __name__ == "__main__":
    main()
