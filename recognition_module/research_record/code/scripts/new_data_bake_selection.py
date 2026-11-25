"""Manual per-clip exception (Rimsha 2026-11-20): for the listed clips, store the TRACKED
person (src/research/quality.select_exerciser) as the primary pose, so that every training
path that reads pose[0] gets the exerciser. All other clips stay pose[0].

Why only deadlift_11: in the Instagram crowd test (results/stage_4_new_data_v3/crowd_selection)
pose[0] lands on a standing bystander on ~6.5 % of deadlift_11's frames, while tracks keeps the
lifter; on the other crowded clips tracks was worse (it drops the lifter), so pose[0] stays the
global choice.

Per frame of the clip, with k = the track's pose index:
  k == 0  unchanged
  k == 1  the two poses are swapped: joints / world_joints / primary_bbox <- other_poses[0],
          and the old primary goes to other_poses (pose_index 0)
  k == -1 (pose[0] exists but the track has no pose: the lifter was not detected, only the
          bystander) -> has_pose false, joints / world_joints empty; the bystander's pose is
          kept under "dropped_poses" for audit (not read by load_candidates)
Each written JSON gets "selection_override": {"method": "tracks", "track_pose_index": k}.
Works in place on the clip folders (they are copies; skeletons_v2_new_v3 stays unchanged).
Refuses a clip that is already baked.

  python scripts/new_data_bake_selection.py --clips-root data/processed/skeletons_v2_new_v3_clips \
      --clips deadlift/new_deadlift_11_DJ1po9nIsP4_c1 deadlift/new_deadlift_11_DJ1po9nIsP4_c2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import TrackConfig, load_candidates, select_exerciser  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-root", required=True)
    ap.add_argument("--clips", nargs="+", required=True)
    a = ap.parse_args()
    for name in a.clips:
        d = REPO / a.clips_root / name
        files = sorted(d.glob("frame_*.json"))
        first = json.loads(files[0].read_text(encoding="utf-8"))
        if "selection_override" in first:
            sys.exit(f"{name} is already baked")
        cands = load_candidates(d)
        assert len(cands) == len(files)
        choice, info = select_exerciser(cands, TrackConfig())
        n = {"kept": 0, "swapped": 0, "dropped": 0, "no_pose": 0}
        for f, cs, k in zip(files, cands, choice):
            j = json.loads(f.read_text(encoding="utf-8"))
            k = int(k)
            if not cs:
                n["no_pose"] += 1
            elif k == 0:
                n["kept"] += 1
            elif k > 0:
                other = j["other_poses"][k - 1]
                old = {"pose_index": 0, "bbox": j.get("primary_bbox"), "joints": j["joints"],
                       "world_joints": j.get("world_joints") or {}}
                j["joints"], j["world_joints"] = other["joints"], other.get("world_joints") or {}
                j["primary_bbox"] = other.get("bbox")
                j["other_poses"][k - 1] = old
                n["swapped"] += 1
            else:
                j["dropped_poses"] = [{"pose_index": 0, "bbox": j.get("primary_bbox"),
                                       "joints": j["joints"],
                                       "world_joints": j.get("world_joints") or {}}] + \
                    list(j.get("other_poses") or [])
                j.update(has_pose=False, joints={}, world_joints={}, other_poses=[],
                         primary_bbox=None)
                n["dropped"] += 1
            j["selection_override"] = {"method": "tracks", "track_pose_index": k,
                                       "reason": "manual per-clip exception 2026-11-20: bystander "
                                                 "under pose[0]"}
            f.write_text(json.dumps(j), encoding="utf-8")
        print(name, n, {k: v for k, v in info.items() if k != "chosen_stats"})


if __name__ == "__main__":
    main()
