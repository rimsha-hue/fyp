"""Stage 8: frozen V-JEPA 2 ViT-L features for the 328 A2 dev clips, computed ONCE and cached (test set
never read: the clip list is the union of the A2 validation folds, asserted disjoint from split["test"]).

Per clip (V-JEPA 2 SSv2 probe protocol, configs/eval/vitl/ssv2.yaml: 16 frames, frame step 4, 2 segments,
3 spatial views at evaluation, 1 augmented view in training, 256 px, ImageNet normalisation):
  train/<id>.npy  (DRAWS, 2 segments, 2048 tokens, 1024) float16
        DRAWS independent draws of the authors' TRAINING pipeline (random segment positions inside each half of
        the clip + RandAugment rand-m7-n4-mstd0.5-inc1 + RandomResizedCrop scale (0.08, 1) ratio (3/4, 4/3)
        + random erasing 0.25, no flip). Probe epoch e uses draw e (DRAWS = 20 = the recipe's 20 epochs, so
        every epoch sees a fresh augmentation exactly as with the authors' online loader).
  eval/<id>.npy   (2 = plain / horizontally flipped, 2 segments, 3 views, 2048, 1024) float16
        the authors' EVALUATION pipeline: segments at fixed positions (start of each half), short side resized
        to 256, 3 crops of 256 tiling the long side (whole frame covered). Flipped = the same frames mirrored
        before the transform (used only by option d).
  meta/<id>.json  frame indices of every draw / segment, frame count, source, seeds.
Encoder: Hugging Face facebook/vjepa2-vitl-fpc64-256 (MIT), encoder only (predictor not run), weights
frozen, fp16 autocast as in evals/video_classification_frozen/eval.py. Tokens = 8 temporal x 16 x 16 = 2048
per 16-frame segment. RNG: every (clip, draw) seeds random / numpy / torch from sha256(clip) so the cache is
reproducible.

  python scripts/vjepa2_features.py --device cuda:0                 # all 328 clips (resumes)
  python scripts/vjepa2_features.py --device cuda:0 --limit 3 --out <scratch>   # smoke test
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.research.vjepa2.data import (clip_sources, make_transforms, num_frames, read_frames,  # noqa: E402
                                      sample_indices, skeleton_frames)

SPLIT = REPO / "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json"
MANIFEST = REPO / "results/stage_6_sgkf_split/manifest_dev_v3.csv"
HF_MODEL = "facebook/vjepa2-vitl-fpc64-256"
HF_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"     # model card licence: MIT (checked 2026-11-22)
FPC, FSTP, SEGMENTS, VIEWS, RES = 16, 4, 2, 3, 256           # configs/eval/vitl/ssv2.yaml


def dev_clips():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev = sorted({n for f in split["folds"] for n in f["val"]})
    assert len(dev) == 328 and not set(dev) & set(split["test"]), "dev list must be the 328 A2 clips, no test"
    return dev


def clip_seed(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s % 2**32)
    torch.manual_seed(s)


def load_encoder(device):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(HF_MODEL, revision=HF_REVISION)
    model.eval().requires_grad_(False).to(device)
    return model


@torch.no_grad()
def encode(model, clips, device, batch=8):
    """clips: tensor (N, C, T, H, W) normalised -> (N, 2048, 1024) float16 on CPU."""
    out = []
    for i in range(0, len(clips), batch):
        x = clips[i:i + batch].to(device, non_blocking=True).float().permute(0, 2, 1, 3, 4)  # -> (B, T, C, H, W)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            h = model.get_vision_features(pixel_values_videos=x)
        out.append(h.half().cpu())
    return torch.cat(out)


def build_clip(name, src, draws):
    """CPU part: frame indices for every draw + eval, read the frames once, apply the transforms."""
    n = num_frames(src)
    n_sk = skeleton_frames(REPO, name)
    if n != n_sk:                              # same frames as the skeletons, for every clip
        raise ValueError(f"{name}: {n} video frames vs {n_sk} skeleton frames")
    s0 = clip_seed(name)
    train_idx = [sample_indices(n, FPC, FSTP, SEGMENTS, True, True, np.random.default_rng(s0 * 1000 + d))
                 for d in range(draws)]
    eval_idx = sample_indices(n, FPC, FSTP, SEGMENTS, False, True, np.random.default_rng(0))
    allidx = sorted({int(i) for seg in [*sum(train_idx, []), *eval_idx] for i in seg})
    frames = read_frames(src, allidx)
    pos = {k: j for j, k in enumerate(allidx)}

    def seg_frames(ix, flip=False):
        f = frames[[pos[int(i)] for i in ix]]
        return np.ascontiguousarray(f[:, :, ::-1]) if flip else f

    tr = make_transforms(training=True, num_views_per_clip=1, crop_size=RES)
    train = []
    for d, segs in enumerate(train_idx):
        seed_all(s0 * 1000 + d)
        train += [tr(seg_frames(ix))[0] for ix in segs]                   # each (C, T, H, W)
    ev = make_transforms(training=False, num_views_per_clip=VIEWS, crop_size=RES)
    evals = [v for flip in (False, True) for ix in eval_idx for v in ev(seg_frames(ix, flip))]
    H, W = frames.shape[1:3]
    meta = {"clip": name, "source": {k: str(v) for k, v in src.items()}, "n_frames": n, "frame_hw": [H, W],
            "seed": s0, "train_indices": [[s.tolist() for s in segs] for segs in train_idx],
            "eval_indices": [s.tolist() for s in eval_idx]}
    return torch.stack(train).half(), torch.stack(evals).half(), meta


def eval_clip(name, src, skel_root="data/processed/skeletons_v2_dev_v3"):
    """Evaluation input only (Stage 9 test pass + its dev rebuild check): the same segment indices,
    frames and transforms as the `evals` part of build_clip -> (2 flip x 2 seg x 3 views, C, T, H, W) fp16."""
    n = num_frames(src)
    n_sk = skeleton_frames(REPO, name, skel_root)
    if n != n_sk:
        raise ValueError(f"{name}: {n} video frames vs {n_sk} skeleton frames")
    eval_idx = sample_indices(n, FPC, FSTP, SEGMENTS, False, True, np.random.default_rng(0))
    allidx = sorted({int(i) for seg in eval_idx for i in seg})
    frames = read_frames(src, allidx)
    pos = {k: j for j, k in enumerate(allidx)}

    def seg_frames(ix, flip=False):
        f = frames[[pos[int(i)] for i in ix]]
        return np.ascontiguousarray(f[:, :, ::-1]) if flip else f

    ev = make_transforms(training=False, num_views_per_clip=VIEWS, crop_size=RES)
    evals = [v for flip in (False, True) for ix in eval_idx for v in ev(seg_frames(ix, flip))]
    meta = {"clip": name, "source": {k: str(v) for k, v in src.items()}, "n_frames": n,
            "eval_indices": [s.tolist() for s in eval_idx]}
    return torch.stack(evals).half(), meta


class ClipSet(torch.utils.data.Dataset):
    def __init__(self, names, sources, draws):
        self.names, self.sources, self.draws = names, sources, draws

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        return (n, *build_clip(n, self.sources[n], self.draws))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(REPO / "workdir/research/s8_vjepa2_feats"))
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("train", "eval", "meta"):
        (out / d).mkdir(parents=True, exist_ok=True)
    names = dev_clips()
    if a.limit:
        names = names[:: max(1, len(names) // a.limit)][: a.limit]
    key = {n: n.replace("/", "__") for n in names}
    todo = [n for n in names if not (out / "eval" / f"{key[n]}.npy").exists()]
    man = pd.read_csv(MANIFEST, dtype={"subject_id": str})
    sources = clip_sources(REPO, todo, man)
    print(f"{len(names)} clips, {len(todo)} to do -> {out}", flush=True)
    device = torch.device(a.device)
    model = load_encoder(device)
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    loader = torch.utils.data.DataLoader(ClipSet(todo, sources, a.draws), batch_size=None, shuffle=False,
                                         num_workers=a.workers, prefetch_factor=1 if a.workers else None)
    t0 = time.time()
    for k, (n, train, evals, meta) in enumerate(loader):
        tt = time.time()
        ftr = encode(model, train, device).reshape(a.draws, SEGMENTS, -1, 1024)
        fev = encode(model, evals, device).reshape(2, SEGMENTS, VIEWS, -1, 1024)
        np.save(out / "train" / f"{key[n]}.npy", ftr.numpy())
        np.save(out / "eval" / f"{key[n]}.npy", fev.numpy())          # written last = clip done
        meta["encode_s"] = round(time.time() - tt, 2)
        (out / "meta" / f"{key[n]}.json").write_text(json.dumps(meta), encoding="utf-8")
        el = time.time() - t0
        print(f"[{k + 1}/{len(todo)}] {n}: {meta['n_frames']} frames, encode {meta['encode_s']} s, "
              f"elapsed {el / 60:.1f} min, eta {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min", flush=True)
    info = {"model": HF_MODEL, "revision": HF_REVISION, "fpc": FPC, "frame_step": FSTP, "segments": SEGMENTS, "views": VIEWS,
            "resolution": RES, "draws": a.draws, "clips": len(names), "split": str(SPLIT.relative_to(REPO)),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda"
            else None}
    (out / "features_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("DONE", info, flush=True)


if __name__ == "__main__":
    main()
