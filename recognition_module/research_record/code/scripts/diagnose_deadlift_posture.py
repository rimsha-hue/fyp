"""Stage 6 deadlift diagnosis, part 2: posture per clip and window (run after diagnose_deadlift.py).

Upright frame = torso within 20 deg of vertical, knee and hip angles > 160 deg (cached world
coordinates, 30 fps); still = upright and mean speed of wrists/hips/shoulders < 0.01 torso/frame.
Crude: world-coordinate knee angles are noisy (curls come out ~0 % upright). Writes
deadlift_diag/posture_by_clip.csv and windows_posture.csv.

  python scripts/diagnose_deadlift_posture.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.dataset_v2 import DataConfig  # noqa: E402
from src.research.preprocess import PreprocessConfig  # noqa: E402

N = ['mid_hip', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
     'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index', 'mid_shoulder',
     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'nose']
I = {n: i for i, n in enumerate(N)}
dcfg = DataConfig("data/processed/skeletons_v2_dev_v3", "world", False, "pose0",
                  PreprocessConfig(include_hands=False, smoothing="savgol", max_gap=5, target_fps=30.0))
cache = REPO / "data/processed/cache_research" / dcfg.key()


def ang(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def frame_feats(j, m):
    torso = j[:, I['mid_shoulder']] - j[:, I['mid_hip']]
    incl = np.degrees(np.arccos(np.clip(np.abs(torso[:, 1]) / (np.linalg.norm(torso, axis=-1) + 1e-9), 0, 1)))
    knee = np.nanmean([ang(j[:, I[f'{s}_hip']], j[:, I[f'{s}_knee']], j[:, I[f'{s}_ankle']])
                       for s in ('left', 'right')], 0)
    hipf = np.nanmean([ang(j[:, I[f'{s}_shoulder']], j[:, I[f'{s}_hip']], j[:, I[f'{s}_knee']])
                       for s in ('left', 'right')], 0)
    sp = np.zeros(len(j))
    sp[1:] = np.linalg.norm(j[1:, [I['left_wrist'], I['right_wrist'], I['mid_hip'], I['mid_shoulder']]]
                            - j[:-1, [I['left_wrist'], I['right_wrist'], I['mid_hip'], I['mid_shoulder']]],
                            axis=-1).mean(-1)
    upright = (incl < 20) & (knee > 160) & (hipf > 160) & m
    still = upright & (sp < 0.01)
    return incl, knee, hipf, sp, upright, still


w = pd.read_csv(REPO / "results/stage_6_sgkf_split/deadlift_diag/windows.csv")
man = pd.read_csv(REPO / "results/stage_6_sgkf_split/manifest_dev_v3.csv").drop_duplicates("name").set_index("name")
src = man["source"].fillna("dev")
F = {}
rows = []
for n in sorted(set(w["clip"])):
    z = np.load(cache / (n.replace("/", "__") + ".npz"))
    j, m = z["joints"], z["mask"].astype(bool)
    F[n] = frame_feats(j, m)
    incl, knee, hipf, sp, up, st = F[n]
    rows.append({"clip": n, "class": man.loc[n, "class"], "source": src[n],
                 "upright_pct": 100 * up[m].mean(), "upright_still_pct": 100 * st[m].mean(),
                 "min_hip_angle": np.nanpercentile(hipf[m], 5),
                 "knee_p5": np.nanpercentile(knee[m], 5)})
c = pd.DataFrame(rows)
c.round(2).to_csv(REPO / "results/stage_6_sgkf_split/deadlift_diag/posture_by_clip.csv", index=False)
c["grp"] = np.where(c["class"] == "deadlift", "deadlift_" + np.where(c.source == "instagram_v3", "instagram", "other"),
                    c["class"])
print("clip posture (median per clip):")
print(c.groupby("grp")[["upright_pct", "upright_still_pct", "min_hip_angle", "knee_p5"]].median().round(1)
      .assign(clips=c.groupby("grp").size()).to_string())

up_w, st_w = [], []
for r in w.itertuples():
    incl, knee, hipf, sp, up, st = F[r.clip]
    up_w.append(100 * up[r.start30:r.start30 + 60].mean())
    st_w.append(100 * st[r.start30:r.start30 + 60].mean())
w["upright_pct"], w["upright_still_pct"] = up_w, st_w
w.round(3).to_csv(REPO / "results/stage_6_sgkf_split/deadlift_diag/windows_posture.csv", index=False)
sh = set(w[w.arm == "A2"]["clip"])
nd = w[w["clip"].isin(sh) & (w.true != "deadlift")].copy()
nd["up_bin"] = pd.cut(nd.upright_pct, [-1, 10, 50, 90, 101], labels=["<10%", "10-50%", "50-90%", ">90%"])
print("\nnon-deadlift shared windows: % predicted deadlift by share of upright frames in the window (n)")
print(nd.groupby(["arm", "up_bin"], observed=True).apply(
    lambda d: f"{100 * (d.pred == 'deadlift').mean():.1f}% ({len(d)})", include_groups=False).unstack())
wr = nd[nd.pred == "deadlift"]
print("\nwrong-deadlift windows: median upright %", wr.groupby("arm").upright_pct.median().round(1).to_dict(),
      "| all non-deadlift windows:", nd.groupby("arm").upright_pct.median().round(1).to_dict())
dlw = w[(w.true == "deadlift") & (w.arm == "A3") & (w.seed == 0)]
dlw = dlw.assign(src=dlw["clip"].map(src))
print("\nA3 deadlift val windows: median upright % by source", dlw.groupby("src").upright_pct.median().round(1).to_dict(),
      "| upright-still %", dlw.groupby("src").upright_still_pct.median().round(1).to_dict())
