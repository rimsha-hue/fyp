"""Pick one reference clip per class for the right-hand pane.

Rules: the clip must be in the VALIDATION set of the demo model's fold (so the
model never trained on it) and never in split["test"]; the raw video must
exist. Among those, prefer .mp4, then the fewest missing-pose frames, then a
length close to 8 s. Deterministic. Writes demo_app/config/reference_clips.json.

  .venv\\Scripts\\python.exe -m demo_app.backend.pick_reference_clips
"""
from __future__ import annotations

import json
import re

import pandas as pd

from demo_app.backend import DEMO, REPO
from demo_app.backend.settings import demo_config


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", "", s.lower())


def raw_video_dir(videos_root, cls: str):
    """data/raw/videos folder for a class ('push_up' -> 'push-up', 'pull_up' -> 'pull Up')."""
    hits = [p for p in videos_root.iterdir() if p.is_dir() and _norm(p.name) == _norm(cls)]
    if len(hits) != 1:
        raise RuntimeError(f"raw video folder for {cls}: {hits}")
    return hits[0]


def main():
    dc = demo_config()["data"]
    man = pd.read_csv(REPO / dc["manifest"], dtype={"subject_id": str})
    split = json.loads((REPO / dc["split"]).read_text(encoding="utf-8"))
    test = set(split["test"])
    val = set(split["folds"][dc["fold"]]["val"])
    run = json.loads((REPO / demo_config()["model"]["run_dir"] / "run_config.json")
                     .read_text(encoding="utf-8"))
    if run["args"]["fold"] != dc["fold"]:
        raise SystemExit(f"model fold {run['args']['fold']} != data.fold {dc['fold']}")
    videos_root = REPO / dc["videos_root"]
    out = {}
    for cls in run["classes"]:
        g = man[(man["class"] == cls) & man.name.isin(val) & ~man.name.isin(test)].copy()
        folder = raw_video_dir(videos_root, cls)
        g["path"] = [folder / f for f in g.filename]
        g = g[[p.exists() for p in g.path]]
        if g.empty:
            raise SystemExit(f"no usable validation clip for {cls}")
        g["not_mp4"] = [p.suffix.lower() != ".mp4" for p in g.path]
        g["dur_off"] = (g.frames / g.effective_fps - 8.0).abs()
        r = g.sort_values(["not_mp4", "no_pose_pct", "dur_off", "name"]).iloc[0]
        assert r["name"] not in test and r["name"] in val
        out[cls] = {"name": r["name"],
                    "video": str(r.path.relative_to(REPO)).replace("\\", "/"),
                    "skeleton_dir": f"{dc['skeletons_root']}/{r['name']}",
                    "effective_fps": float(r.effective_fps), "frames": int(r.frames),
                    "no_pose_pct": float(r.no_pose_pct), "camera_view": r.camera_view,
                    "subject_id": r.subject_id}
    doc = {"rule": "fold %d validation clip (never test), prefer mp4, fewest missing poses, "
                   "length near 8 s" % dc["fold"],
           "fold": dc["fold"], "split_test_sha256": split.get("test_sha256"), "clips": out}
    path = DEMO / "config/reference_clips.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    for c, v in out.items():
        print(f"{c:22s} {v['name']}  ({v['frames']} fr, {v['no_pose_pct']:.1f}% no pose)")
    print("->", path)


if __name__ == "__main__":
    main()
