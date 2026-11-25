"""Per-frame skeleton quality gate and person selection (Stage 3).

MediaPipe returns confident-looking but wrong skeletons on hard frames
(lying poses, close-ups, occlusion). A wrong skeleton is worse than a missing
one, so implausible frames are marked as missing and handed to gap handling.

Checks per frame (all thresholds in QualityConfig, set from data properties,
never from model results):
  out_of_frame   shoulders far outside the image (frame rejected)
  (hips outside the image only mask the lower body: joint-level, not frame-level)
  tiny           person too small (torso, or shoulder width when hips are masked)
  low_visibility mean torso (or shoulder) visibility below a minimum
  bone_outlier   limb lengths (world coords, unmasked limbs) far from the clip's median
  spike          pose far from BOTH neighbouring frames (isolated jump)

Person selection ("tracks"): poses are linked into tracks over the clip and ONE
track (the exerciser: coverage x size/motion) is kept; see select_exerciser.
"pose0" keeps MediaPipe's first pose (v1 behaviour, the baseline).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
TORSO = [L_SH, R_SH, L_HIP, R_HIP]
BODY = list(range(11, 29))
LIMBS = [(L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
         (L_HIP, L_KN), (L_KN, L_AN), (R_HIP, R_KN), (R_KN, R_AN)]


@dataclass
class QualityConfig:
    frame_margin: float = 0.15        # torso landmark may lie this far outside [0,1]
    min_torso_img: float = 0.04       # image torso length (normalised units)
    min_torso_visibility: float = 0.3
    bone_tolerance: float = 0.5       # |len/median - 1| above this = outlier
    max_bone_outliers: int = 2        # more outlier limbs than this rejects the frame
    spike_dist: float = 0.6           # torso lengths, to both neighbours
    min_frames_for_stats: int = 5


def _torso_len(xy):
    sh = (xy[..., L_SH, :] + xy[..., R_SH, :]) / 2
    hp = (xy[..., L_HIP, :] + xy[..., R_HIP, :]) / 2
    return np.linalg.norm(sh - hp, axis=-1)


def _pose_dist(a, b):
    d = np.linalg.norm(a[..., BODY, :] - b[..., BODY, :], axis=-1).mean(-1)
    return d / np.maximum((_torso_len(a) + _torso_len(b)) / 2, 1e-3)


# ------------------------------------------------------------- loading (v2)
def load_candidates(video_dir: Path):
    """All poses per frame from v1/v2 JSONs.
    Returns list over frames of lists of dicts {img (33,2), vis (33,), world (33,3), area}."""
    from src.pipeline.extract_frame_skeletons import LANDMARK_NAMES

    def arr(j, keys):
        return np.array([[j[n][k] for k in keys] for n in LANDMARK_NAMES], np.float32)

    out = []
    for f in sorted(Path(video_dir).glob("frame_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        cands = []
        if d.get("has_pose") and len(d.get("joints") or {}) == 33:
            poses = [{"joints": d["joints"], "world_joints": d.get("world_joints") or {},
                      "bbox": d.get("primary_bbox")}] + list(d.get("other_poses") or [])
            for p in poses:
                img = arr(p["joints"], "xy")
                world = arr(p["world_joints"], "xyz") if len(p["world_joints"]) == 33 \
                    else np.full((33, 3), np.nan, np.float32)
                vis = np.array([p["joints"][n].get("visibility", 0.0) for n in LANDMARK_NAMES],
                               np.float32)
                span = img.max(0) - img.min(0)
                cands.append({"img": img, "vis": vis, "world": world,
                              "area": float(span[0] * span[1])})
        out.append(cands)
    return out


# ------------------------------------------------- clip-level exerciser selection
@dataclass
class TrackConfig:
    duplicate_dist: float = 0.3   # two poses in one frame closer than this = same person
    match_on: str = "centre"      # "centre" (torso centre + scale) | "pose" (full-body distance)
    match_dist: float = 0.5       # max matching distance (torso lengths) to continue a track
    max_gap: int = 15             # frames a track may be unseen and still continue
    stitch_dist: float = 1.0      # max centre distance to join a non-overlapping piece; 0 = off
    max_scale_ratio: float = 1.5  # torso-length ratio allowed when matching / stitching
    min_coverage: float = 0.2     # tracks covering less of the detected frames are not eligible


def _centre(img):
    return img[..., TORSO, :].mean(-2)


def _centre_dist(a, b, max_ratio):
    """Torso-centre distance in torso lengths; inf if the scales differ too much.
    Torso centre and size stay stable while limbs move fast during a rep."""
    ta, tb = float(_torso_len(a)), float(_torso_len(b))
    if min(ta, tb) < 1e-4 or max(ta, tb) / min(ta, tb) > max_ratio:
        return np.inf
    return float(np.linalg.norm(_centre(a) - _centre(b)) / ((ta + tb) / 2))


def dedupe(cs: list[dict], cfg: TrackConfig) -> list[int]:
    """Indices of candidates kept after merging near-duplicate poses of one
    person in the same frame (keep the one with higher mean body visibility)."""
    order = sorted(range(len(cs)), key=lambda k: -cs[k]["vis"][BODY].mean())
    keep = []
    for k in order:
        if all(_pose_dist(cs[k]["img"], cs[j]["img"]) >= cfg.duplicate_dist for j in keep):
            keep.append(k)
    return sorted(keep)


def build_tracks(cands: list[list[dict]], cfg: TrackConfig = TrackConfig()):
    """Link per-frame poses into tracks (Hungarian matching on torso-centre
    distance, scale-checked). Returns a list of tracks; each track is a list of
    (frame, candidate index)."""
    from scipy.optimize import linear_sum_assignment

    tracks, last = [], []          # last[i] = (frame, img) of track i
    for t, cs in enumerate(cands):
        ks = dedupe(cs, cfg) if cs else []
        active = [i for i, (lt, _) in enumerate(last) if t - lt <= cfg.max_gap + 1]
        assigned = set()
        if ks and active:
            if cfg.match_on == "centre":
                cost = np.array([[_centre_dist(last[i][1], cs[k]["img"], cfg.max_scale_ratio)
                                  for k in ks] for i in active])
            else:
                cost = np.array([[float(_pose_dist(last[i][1], cs[k]["img"])) for k in ks]
                                 for i in active])
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e6))
            for r, c in zip(rows, cols):
                if cost[r, c] <= cfg.match_dist:
                    i = active[r]
                    tracks[i].append((t, ks[c]))
                    last[i] = (t, cs[ks[c]]["img"])
                    assigned.add(ks[c])
        for k in ks:
            if k not in assigned:
                tracks.append([(t, k)])
                last.append((t, cs[k]["img"]))
    return tracks


def track_score(track, cands, n_detected: int) -> dict:
    """coverage = share of detected frames in the track; size = median bbox
    area; motion = median body-joint displacement between consecutive track
    frames (torso lengths)."""
    imgs = [cands[t][k]["img"] for t, k in track]
    areas = [cands[t][k]["area"] for t, k in track]
    disp = [float(_pose_dist(imgs[i], imgs[i + 1]))
            for i in range(len(track) - 1) if track[i + 1][0] - track[i][0] == 1]
    return {"frames": len(track), "coverage": len(track) / max(n_detected, 1),
            "size": float(np.median(areas)), "motion": float(np.median(disp)) if disp else 0.0}


def select_exerciser(cands: list[list[dict]], cfg: TrackConfig = TrackConfig()):
    """Choose ONE track per clip: the exerciser is usually the largest, most
    visible and moving person. score = coverage * (size_rel + motion_rel) / 2
    among tracks with coverage >= min_coverage (all tracks if none qualify).
    Frames where the chosen track has no pose get -1 (missing): no fallback to
    another person. Returns (choice per frame, info dict)."""
    n_det = sum(1 for cs in cands if cs)
    choice = np.full(len(cands), -1)
    tracks = build_tracks(cands, cfg)
    if not tracks:
        return choice, {"n_tracks": 0}
    stats = [track_score(tr, cands, n_det) for tr in tracks]
    elig = [i for i, s in enumerate(stats) if s["coverage"] >= cfg.min_coverage] or \
        list(range(len(tracks)))
    max_size = max(stats[i]["size"] for i in elig) or 1.0
    max_motion = max(stats[i]["motion"] for i in elig) or 1.0
    scores = {i: stats[i]["coverage"] * (stats[i]["size"] / max_size +
                                         stats[i]["motion"] / max_motion) / 2 for i in elig}
    best = max(scores, key=scores.get)
    chosen, stitched = stitch(tracks, best, cands, cfg)
    for t, k in chosen:
        choice[t] = k
    return choice, {"n_tracks": len(tracks), "chosen": best, "chosen_stats": stats[best],
                    "eligible": len(elig), "score": scores[best], "stitched_pieces": stitched,
                    "frames_after_stitch": len(chosen)}


def stitch(tracks, best: int, cands, cfg: TrackConfig):
    """Join pieces of the chosen person's track that were split by detection
    gaps or fast motion: a piece is added if it does not overlap the current
    track in time and its nearest end lies within stitch_dist torso lengths
    (and similar scale) of the track's neighbouring frame. Repeats until no
    piece can be added. Returns (frames list, number of pieces added)."""
    cur = sorted(tracks[best])
    used, added = {best}, 0
    changed = cfg.stitch_dist > 0
    while changed:
        changed = False
        frames = {t for t, _ in cur}
        for i, tr in enumerate(tracks):
            if i in used or frames & {t for t, _ in tr}:
                continue
            t0, t1 = tr[0][0], tr[-1][0]
            before = [p for p in cur if p[0] < t0]
            after = [p for p in cur if p[0] > t1]
            ok = False
            if before:
                tb, kb = before[-1]
                ok |= _centre_dist(cands[tb][kb]["img"], cands[t0][tr[0][1]]["img"],
                                   cfg.max_scale_ratio) <= cfg.stitch_dist
            if after:
                ta, ka = after[0]
                ok |= _centre_dist(cands[ta][ka]["img"], cands[t1][tr[-1][1]]["img"],
                                   cfg.max_scale_ratio) <= cfg.stitch_dist
            if ok:
                cur = sorted(cur + list(tr))
                used.add(i)
                added += 1
                changed = True
                break
    return cur, added


# ------------------------------------------------------------- quality gate
SHOULDERS = [L_SH, R_SH]
LOWER_BODY = list(range(23, 33))      # hips, knees, ankles, heels, feet
UPPER_BODY = list(range(11, 17))      # shoulders, elbows, wrists


def _pose_dist_joints(a, b, joints):
    d = np.linalg.norm(a[joints] - b[joints], axis=-1).mean()
    ta = np.linalg.norm(a[L_SH] - a[R_SH])
    tb = np.linalg.norm(b[L_SH] - b[R_SH])
    return d / max((ta + tb) / 2, 1e-3)    # shoulder width: defined when hips are masked


def quality_gate(img: np.ndarray, vis: np.ndarray, world: np.ndarray,
                 present: np.ndarray, cfg: QualityConfig = QualityConfig()):
    """img (T,33,2), vis (T,33), world (T,33,3), present (T,) bool.

    Frame-level rejection only for: shoulders out of frame, tiny person,
    invisible shoulders, limb-length outliers, isolated spikes.
    Joint-level masking: if a hip lies outside the image (+margin), the lower
    body (hips..feet) is masked instead of rejecting the frame; the remaining
    checks then use only the unmasked joints.
    Returns ok (T,) bool, reasons dict (T,) bool, joint_ok (T,33) bool and
    lower_masked (T,) bool."""
    T = len(present)
    r = {k: np.zeros(T, bool) for k in
         ("out_of_frame", "tiny", "low_visibility", "bone_outlier", "spike")}
    p = present.copy()
    joint_ok = np.repeat(p[:, None], 33, axis=1)
    lower_masked = np.zeros(T, bool)
    if p.any():
        def outside(j):
            x = img[:, j]
            return ((x < -cfg.frame_margin) | (x > 1 + cfg.frame_margin)).any(axis=(1, 2))
        r["out_of_frame"] = p & outside(SHOULDERS)
        lower_masked = p & ~r["out_of_frame"] & outside([L_HIP, R_HIP])
        joint_ok[np.ix_(lower_masked, LOWER_BODY)] = False

        size = np.where(lower_masked, np.linalg.norm(img[:, L_SH] - img[:, R_SH], axis=-1),
                        _torso_len(img))
        r["tiny"] = p & (size < cfg.min_torso_img)
        vis_j = np.where(lower_masked, vis[:, SHOULDERS].mean(1), vis[:, TORSO].mean(1))
        r["low_visibility"] = p & (vis_j < cfg.min_torso_visibility)

        good_world = p & np.isfinite(world).all(axis=(1, 2))
        if good_world.sum() >= cfg.min_frames_for_stats:
            lens = np.stack([np.linalg.norm(world[:, a] - world[:, b], axis=-1)
                             for a, b in LIMBS], 1)
            limb_ok = np.stack([joint_ok[:, a] & joint_ok[:, b] for a, b in LIMBS], 1)
            lens = np.where(limb_ok, lens, np.nan)
            ref = good_world & ~lower_masked
            with warnings.catch_warnings():            # all-NaN limb (masked everywhere)
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(lens[ref], axis=0) if ref.sum() >= cfg.min_frames_for_stats \
                    else np.nanmedian(lens[good_world], axis=0)
            with np.errstate(invalid="ignore"):
                dev = np.abs(lens / np.maximum(med, 1e-6) - 1) > cfg.bone_tolerance
            r["bone_outlier"] = good_world & (np.nan_to_num(dev).sum(1) > cfg.max_bone_outliers)

        idx = np.where(p)[0]
        for k in range(1, len(idx) - 1):
            a, b, c = idx[k - 1], idx[k], idx[k + 1]
            if b - a == 1 and c - b == 1:
                if lower_masked[[a, b, c]].any():
                    da = _pose_dist_joints(img[a], img[b], UPPER_BODY)
                    dc = _pose_dist_joints(img[c], img[b], UPPER_BODY)
                else:
                    da, dc = _pose_dist(img[a], img[b]), _pose_dist(img[c], img[b])
                if da > cfg.spike_dist and dc > cfg.spike_dist:
                    r["spike"][b] = True
    bad = np.zeros(T, bool)
    for v in r.values():
        bad |= v
    ok = p & ~bad
    joint_ok &= ok[:, None]
    return ok, r, joint_ok, lower_masked


SELECTIONS = ("pose0", "tracks")


def gate_clip(video_dir: Path, cfg: QualityConfig = QualityConfig(), selection: str = "tracks",
              track_cfg: TrackConfig = TrackConfig()):
    """Load a clip, choose the person ("pose0" = MediaPipe's first pose, as in
    v1; "tracks" = clip-level exerciser track), run the gate.
    Returns dict with img, vis, world (T,33,·; NaN where no pose), present,
    ok, reasons, choice, selection_info."""
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}")
    cands = load_candidates(video_dir)
    if selection == "tracks":
        choice, sel_info = select_exerciser(cands, track_cfg)
    else:
        choice, sel_info = np.array([0 if c else -1 for c in cands]), {}
    T = len(cands)
    img = np.full((T, 33, 2), np.nan, np.float32)
    world = np.full((T, 33, 3), np.nan, np.float32)
    vis = np.zeros((T, 33), np.float32)
    for t, (cs, k) in enumerate(zip(cands, choice)):
        if k >= 0:
            img[t], world[t], vis[t] = cs[k]["img"], cs[k]["world"], cs[k]["vis"]
    present = choice >= 0
    ok, reasons, joint_ok, lower_masked = quality_gate(img, vis, world, present, cfg)
    return {"img": img, "vis": vis, "world": world, "present": present, "ok": ok,
            "joint_ok": joint_ok, "lower_masked": lower_masked,
            "reasons": reasons, "choice": choice, "selection_info": sel_info,
            "n_candidates": np.array([len(c) for c in cands])}
