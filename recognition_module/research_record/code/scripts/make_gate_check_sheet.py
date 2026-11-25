"""Blind labelling sheets to measure the quality gate and person selection.

Sheet A (gate): N accepted + N rejected frames, random with a fixed seed, from
all clips, person = pose[0] (baseline), current gate (incl. joint masking).
Items are shuffled together; the label file does NOT say which frames were
rejected (key stored separately) so the labeller is not biased.
  labels: C = skeleton correct, P = partly wrong, W = wrong pose / wrong person,
          U = cannot tell
Sheet B (selection, optional): N random frames with >= 2 detected poses; every
pose is drawn in its own colour with its number. Label = number of the pose on
the exerciser, 0 if none of them, U if unsure.

Outputs (UTF-8) in --out-dir:
  A_labels.csv, A_key.csv, A_pages/page_XX.jpg, B_labels.csv, B_key.csv,
  B_pages/page_XX.jpg, sheet_info.json

  python scripts/make_gate_check_sheet.py --out-dir results/stage_3_gate_check
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.quality import QualityConfig, gate_clip, load_candidates  # noqa: E402

CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (15, 19), (16, 20)]
COLOURS = [(0, 255, 0), (255, 0, 255), (0, 200, 255), (255, 128, 0)]
TILE_W = 400


def draw(img, xy, joint_ok, colour, number=None):
    h, w = img.shape[:2]
    P = [(int(x * w), int(y * h)) for x, y in xy]
    for a, b in CONN:
        if joint_ok[a] and joint_ok[b]:
            cv2.line(img, P[a], P[b], colour, 2)
    for i in range(11, 33):
        if joint_ok[i]:
            cv2.circle(img, P[i], 3, (0, 0, 255), -1)
    if number is not None:
        x, y = P[0]
        cv2.putText(img, str(number), (max(x - 10, 0), max(y - 12, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 3)


def frame_img(frames_root: Path, name, t):
    f = sorted((frames_root / name).glob("frame_*.jpg"))[t]
    im = cv2.imread(str(f))
    return cv2.resize(im, None, fx=TILE_W / im.shape[1], fy=TILE_W / im.shape[1])


def label_bar(im, text):
    cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(im, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return im


def pages(tiles, out_dir: Path, per_page=12, cols=3):
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in range(0, len(tiles), per_page):
        chunk = tiles[p:p + per_page]
        h = max(t.shape[0] for t in chunk)
        chunk = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in chunk]
        while len(chunk) % cols:
            chunk.append(np.zeros_like(chunk[0]))
        grid = np.vstack([np.hstack(chunk[i:i + cols]) for i in range(0, len(chunk), cols)])
        cv2.imwrite(str(out_dir / f"page_{p // per_page + 1:02d}.jpg"), grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--out-dir", default="results/stage_3_gate_check")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-clip", type=int, default=2,
                    help="sheet B: at most this many frames from one clip")
    ap.add_argument("--sheets", choices=["AB", "B"], default="AB",
                    help="B = regenerate only sheet B (allowed only while it is unlabelled)")
    a = ap.parse_args()
    sk, fr, out = REPO / a.skeletons, REPO / a.frames, REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if a.sheets == "AB":
        for f in ("A_labels.csv", "B_labels.csv"):
            if (out / f).exists():
                sys.exit(f"{out / f} exists; refusing to overwrite labels")
    elif (out / "B_labels.csv").exists():
        old = pd.read_csv(out / "B_labels.csv", dtype=str).fillna("")
        if (old["label"].str.strip() != "").any():
            sys.exit("B_labels.csv already has labels; refusing to regenerate sheet B")
    rng = np.random.default_rng(a.seed)
    cfg = QualityConfig()
    do_a = a.sheets == "AB"

    acc, rej, multi_by_clip = [], [], {}
    classes = sorted(p.name for p in sk.iterdir() if p.is_dir())
    for ci, cls in enumerate(classes):
        for vd in sorted(p for p in (sk / cls).iterdir() if p.is_dir()):
            name = f"{cls}/{vd.name}"
            if do_a:
                g = gate_clip(vd, cfg, selection="pose0")
                acc += [(name, int(t)) for t in np.where(g["ok"])[0]]
                rej += [(name, int(t)) for t in np.where(g["present"] & ~g["ok"])[0]]
                n_cands = g["n_candidates"]
            else:
                n_cands = np.array([len(c) for c in load_candidates(vd)])
            m = np.where(n_cands >= 2)[0]
            if len(m):
                multi_by_clip[name] = [int(t) for t in m]
        print(f"  class {ci + 1}/{len(classes)} {cls}", flush=True)

    def sample(pool, n, generator=rng):
        idx = generator.choice(len(pool), min(n, len(pool)), replace=False)
        return [pool[i] for i in sorted(idx)]

    info_path = out / "sheet_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    if do_a:
        sheet_a(a, sk, fr, out, cfg, rng, sample, acc, rej, info)

    # ---- sheet B: at most max_per_clip random frames per clip, then n at random.
    # Own generator, so sheet B is identical whether made alone or with sheet A.
    rng_b = np.random.default_rng(a.seed)
    pool = []
    for name in sorted(multi_by_clip):
        fr_idx = multi_by_clip[name]
        k = min(a.max_per_clip, len(fr_idx))
        pool += [(name, int(t)) for t in sorted(rng_b.choice(fr_idx, k, replace=False))]
    picked = sample(pool, a.n, rng_b)
    tiles, keyb = [], []
    for i, (name, t) in enumerate(picked, 1):
        cands = load_candidates(sk / name)[t]
        im = frame_img(fr, name, t)
        for k, c in enumerate(cands):
            draw(im, c["img"], np.ones(33, bool), COLOURS[k % len(COLOURS)], number=k + 1)
        tiles.append(label_bar(im, f"B{i:03d}  poses: {len(cands)}"))
        keyb.append({"item": f"B{i:03d}", "clip": name, "frame": t, "n_poses": len(cands)})
    bp = out / "B_pages"
    if bp.exists():
        for old in bp.glob("page_*.jpg"):          # old pages of the unlabelled sheet B
            old.unlink()
    pages(tiles, bp)
    pd.DataFrame(keyb).to_csv(out / "B_key.csv", index=False, encoding="utf-8")
    pd.DataFrame({"item": [k["item"] for k in keyb], "label": "", "note": ""}).to_csv(
        out / "B_labels.csv", index=False, encoding="utf-8")

    info.update({"seed": a.seed, "n_per_group": a.n, "selection": "pose0",
                 "quality_config": cfg.__dict__,
                 "B_sampling": f"<= {a.max_per_clip} random frames per clip with >= 2 poses, "
                               f"then {a.n} at random (seed {a.seed}, own generator)",
                 "B_pool": {"clips_with_multi_person": len(multi_by_clip),
                            "multi_person_frames": int(sum(map(len, multi_by_clip.values()))),
                            "pool_after_cap": len(pool)},
                 "labels_A": "C = correct, P = partly wrong, W = wrong pose/person, U = cannot tell",
                 "labels_B": "number of the pose on the exerciser, 0 = none, U = unsure"})
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("population", "B_pool") if k in info}))


def sheet_a(a, sk, fr, out, cfg, rng, sample, acc, rej, info):
    items = [(n, t, "accepted") for n, t in sample(acc, a.n)] + \
            [(n, t, "rejected") for n, t in sample(rej, a.n)]
    order = rng.permutation(len(items))
    items = [items[i] for i in order]
    tiles, key = [], []
    by_clip = {}
    for i, (name, t, verdict) in enumerate(items, 1):
        if name not in by_clip:
            by_clip[name] = gate_clip(sk / name, cfg, selection="pose0")
        g = by_clip[name]
        im = frame_img(fr, name, t)
        jok = g["joint_ok"][t] if verdict == "accepted" else g["present"][t] & np.ones(33, bool)
        draw(im, g["img"][t], jok, COLOURS[0])
        tiles.append(label_bar(im, f"A{i:03d}"))
        reasons = "+".join(k for k, v in g["reasons"].items() if v[t])
        key.append({"item": f"A{i:03d}", "clip": name, "frame": t, "gate": verdict,
                    "reasons": reasons, "lower_masked": bool(g["lower_masked"][t])})
    pages(tiles, out / "A_pages")
    pd.DataFrame(key).to_csv(out / "A_key.csv", index=False, encoding="utf-8")
    pd.DataFrame({"item": [k["item"] for k in key], "label": "", "note": ""}).to_csv(
        out / "A_labels.csv", index=False, encoding="utf-8")
    info["population"] = {"accepted_frames": len(acc), "rejected_frames": len(rej)}


if __name__ == "__main__":
    main()
