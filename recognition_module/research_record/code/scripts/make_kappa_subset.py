"""Blind 50-item subset of the gate-check sheets for a second labeller (Cohen's kappa).

Items are drawn from sheet A and sheet B in proportion to their sizes (fixed
seed), re-rendered exactly as on the original sheets, renumbered K001.. and
shuffled. The tile header says which question applies: [A] = is the skeleton
correct (C/P/W/U), [B] = which numbered pose is the exerciser (1/2/0/U).
The second labeller must not see A_labels/B_labels or the keys.

Outputs in <dir>/kappa: K_labels.csv (item, sheet, label, note), K_key.csv
(item -> original item), K_pages/page_XX.jpg, kappa_info.json.

  python scripts/make_kappa_subset.py --dir results/stage_3_gate_check --n 50
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from make_gate_check_sheet import COLOURS, draw, frame_img, label_bar, pages  # noqa: E402
from src.research.quality import QualityConfig, gate_clip, load_candidates  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/stage_3_gate_check")
    ap.add_argument("--skeletons", default="data/processed/skeletons_v2")
    ap.add_argument("--frames", default="data/processed/frames")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d, sk, fr = REPO / a.dir, REPO / a.skeletons, REPO / a.frames
    out = d / "kappa"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "K_labels.csv").exists():
        old = pd.read_csv(out / "K_labels.csv", dtype=str, encoding="utf-8-sig").fillna("")
        if (old["label"].str.strip() != "").any():
            sys.exit("K_labels.csv already has labels; refusing to overwrite")

    ka, kb = pd.read_csv(d / "A_key.csv"), pd.read_csv(d / "B_key.csv")
    n_a = round(a.n * len(ka) / (len(ka) + len(kb)))
    n_b = a.n - n_a
    rng = np.random.default_rng(a.seed)
    pick_a = ka.iloc[sorted(rng.choice(len(ka), n_a, replace=False))]
    pick_b = kb.iloc[sorted(rng.choice(len(kb), n_b, replace=False))]
    items = [("A", r) for _, r in pick_a.iterrows()] + [("B", r) for _, r in pick_b.iterrows()]
    items = [items[i] for i in rng.permutation(len(items))]

    cfg, gates, tiles, key = QualityConfig(), {}, [], []
    for i, (sheet, r) in enumerate(items, 1):
        name, t, kid = r["clip"], int(r["frame"]), f"K{i:03d}"
        im = frame_img(fr, name, t)
        if sheet == "A":                     # same drawing as sheet A
            if name not in gates:
                gates[name] = gate_clip(sk / name, cfg, selection="pose0")
            g = gates[name]
            jok = g["joint_ok"][t] if r["gate"] == "accepted" else \
                g["present"][t] & np.ones(33, bool)
            draw(im, g["img"][t], jok, COLOURS[0])
            tiles.append(label_bar(im, f"{kid} [A] correct? C/P/W/U"))
        else:                                # same drawing as sheet B
            cands = load_candidates(sk / name)[t]
            for k, c in enumerate(cands):
                draw(im, c["img"], np.ones(33, bool), COLOURS[k % len(COLOURS)], number=k + 1)
            tiles.append(label_bar(im, f"{kid} [B] exerciser? 1/2/0/U"))
        key.append({"item": kid, "sheet": sheet, "orig_item": r["item"], "clip": name,
                    "frame": t})
    kp = out / "K_pages"
    if kp.exists():
        for old in kp.glob("page_*.jpg"):
            old.unlink()
    pages(tiles, kp)
    pd.DataFrame(key).to_csv(out / "K_key.csv", index=False, encoding="utf-8")
    pd.DataFrame({"item": [k["item"] for k in key], "sheet": [k["sheet"] for k in key],
                  "label": "", "note": ""}).to_csv(out / "K_labels.csv", index=False,
                                                   encoding="utf-8")
    info = {"seed": a.seed, "n": a.n, "from_A": n_a, "from_B": n_b,
            "labels_A": "C = correct, P = partly wrong, W = wrong pose/person, U = cannot tell",
            "labels_B": "number of the pose on the exerciser, 0 = none, U = unsure; "
                        "note 'dup' if both poses are on the exerciser"}
    (out / "kappa_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
