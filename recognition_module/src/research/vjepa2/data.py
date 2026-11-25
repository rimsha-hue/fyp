"""Stage 8 data: which RGB frames feed V-JEPA 2, and how they are transformed (MIT parts credited in
__init__.py).

- Clip sources (ours): the 291 A2 dev clips are the original .mp4 files in data/raw/videos (found by file
  name, SHA-256 checked against the manifest); the 37 A2 YouTube clips have no stand-alone file, so their
  frames are read from data/processed/frames_new/<source>/frame_XXXXXX.jpg over the clip's
  [first_frame, last_frame] range in data/metadata/new_clips_v2.csv (the exact frames the skeletons were
  extracted from; frame counts checked equal).
- `sample_indices`: V-JEPA 2 src/datasets/video_dataset.py loadvideo_decord, index logic copied
  (np.random -> an explicit Generator; behaviour unchanged).
- `make_transforms`, `VideoTransform`, `EvalVideoTransform`: evals/video_classification_frozen/utils.py,
  copied; the settings in `PROBE_DATA` are those of eval.py make_dataloader (random_horizontal_flip=False,
  aspect (0.75, 4/3), scale (0.08, 1.0), reprob 0.25, RandAugment on, no motion shift).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms

import src.research.vjepa2.video.transforms as video_transforms
import src.research.vjepa2.video.volume_transforms as volume_transforms
from src.research.vjepa2.video.randerase import RandomErasing

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))      # eval.py DEFAULT_NORMALIZATION
PROBE_DATA = dict(random_horizontal_flip=False, random_resize_aspect_ratio=(0.75, 4 / 3),
                  random_resize_scale=(0.08, 1.0), reprob=0.25, auto_augment=True, motion_shift=False,
                  normalize=IMAGENET)


# ----------------------------------------------------------------------------------------- sources
def clip_sources(repo: Path, names, manifest: pd.DataFrame, check_sha: bool = True) -> dict:
    """name -> {"kind": "video", "path"} or {"kind": "frames", "dir", "first", "last"}."""
    raw = repo / "data/raw/videos"
    index = {}
    for p in raw.rglob("*"):                  # .mp4 and .MOV (and any other container) files
        if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"} and "downloaded_videos_new" not in p.parts:
            index.setdefault(p.name, []).append(p)
    yt = pd.read_csv(repo / "data/metadata/new_clips_v2.csv").set_index("name")
    man = manifest.drop_duplicates("name").set_index("name")
    out = {}
    for n in names:
        if n.split("/")[1].startswith("new_"):
            r = yt.loc[n]
            out[n] = {"kind": "frames", "dir": repo / r["frames_dir"], "first": int(r["first_frame"]),
                      "last": int(r["last_frame"])}
            continue
        r = man.loc[n]
        cands = index.get(str(r["filename"]), [])
        has_sha = isinstance(r["video_sha256"], str)
        if check_sha and has_sha:
            cands = [c for c in cands if hashlib.sha256(c.read_bytes()).hexdigest() == r["video_sha256"]]
        if len(cands) != 1:
            raise FileNotFoundError(f"{n}: {len(cands)} matching videos for {r['filename']}")
        # 44 push_up rows have no video_sha256 in the manifest: unique file name + frame count check only
        out[n] = {"kind": "video", "path": cands[0], "verified": "sha256" if has_sha else "name+frames"}
    return out


def skeleton_frames(repo: Path, name: str, root: str = "data/processed/skeletons_v2_dev_v3") -> int:
    """Skeleton frame count (root = data/processed/skeletons_v2 for test clips: the dev folder has none)."""
    return len(list((repo / root / name).glob("frame_*.json")))


def num_frames(src: dict) -> int:
    if src["kind"] in ("frames", "span"):    # span = frames [first, last] of a longer video (Fit3D)
        return src["last"] - src["first"] + 1
    cap = cv2.VideoCapture(str(src["path"]))
    n = 0                                     # decoded count (the header count can be off by a few)
    while cap.grab():
        n += 1
    cap.release()
    return n


def read_frames(src: dict, indices) -> np.ndarray:
    """RGB uint8 (len(indices), H, W, 3), in the order of `indices` (repeats allowed)."""
    if src["kind"] == "span":                 # indices are relative to the span start
        return read_frames({"kind": "video", "path": src["path"]}, [src["first"] + int(i) for i in indices])
    want = sorted(set(int(i) for i in indices))
    got = {}
    if src["kind"] == "frames":
        for i in want:
            im = cv2.imread(str(src["dir"] / f"frame_{src['first'] + i:06d}.jpg"))
            got[i] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    else:
        cap = cv2.VideoCapture(str(src["path"]))
        k, j = 0, 0
        while j < len(want):
            ok, fr = cap.read()
            if not ok:
                break
            if k == want[j]:
                got[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                j += 1
            k += 1
        cap.release()
        if j < len(want):
            raise IndexError(f"{src['path']}: frame {want[j]} not decoded ({k} frames)")
    return np.stack([got[int(i)] for i in indices])


# ----------------------------------------------------------------------------------------- sampling
def sample_indices(n_frames: int, fpc: int, fstp: int, num_clips: int, random_clip_sampling: bool,
                   allow_clip_overlap: bool, rng: np.random.Generator):
    """loadvideo_decord frame indices (len(vr) = n_frames); returns a list of num_clips index arrays."""
    clip_len = int(fpc * fstp)
    partition_len = n_frames // num_clips
    clip_indices = []
    for i in range(num_clips):
        if partition_len > clip_len:
            end_indx = clip_len
            if random_clip_sampling:
                end_indx = int(rng.integers(clip_len, partition_len))
            start_indx = end_indx - clip_len
            indices = np.linspace(start_indx, end_indx, num=fpc)
            indices = np.clip(indices, start_indx, end_indx - 1).astype(np.int64)
            indices = indices + i * partition_len
        else:
            if not allow_clip_overlap:
                indices = np.linspace(0, partition_len, num=partition_len // fstp)
                indices = np.concatenate((indices, np.ones(fpc - partition_len // fstp) * partition_len))
                indices = np.clip(indices, 0, partition_len - 1).astype(np.int64)
                indices = indices + i * partition_len
            else:
                sample_len = min(clip_len, n_frames) - 1
                indices = np.linspace(0, sample_len, num=sample_len // fstp)
                indices = np.concatenate((indices, np.ones(fpc - sample_len // fstp) * sample_len))
                indices = np.clip(indices, 0, sample_len - 1).astype(np.int64)
                clip_step = 0
                if n_frames > clip_len:
                    clip_step = (n_frames - clip_len) // (num_clips - 1)
                indices = indices + i * clip_step
        clip_indices.append(indices)
    return clip_indices


# --------------------------------------------------------------------------------------- transforms
def tensor_normalize(tensor, mean, std):
    if tensor.dtype == torch.uint8:
        tensor = tensor.float()
        tensor = tensor / 255.0
    if isinstance(mean, list):
        mean = torch.tensor(mean)
    if isinstance(std, list):
        std = torch.tensor(std)
    tensor = tensor - mean
    tensor = tensor / std
    return tensor


class VideoTransform(object):

    def __init__(self, training=True, random_horizontal_flip=True, random_resize_aspect_ratio=(3 / 4, 4 / 3),
                 random_resize_scale=(0.3, 1.0), reprob=0.0, auto_augment=False, motion_shift=False,
                 crop_size=224, normalize=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
        self.training = training
        short_side_size = int(crop_size * 256 / 224)
        self.eval_transform = video_transforms.Compose([
            video_transforms.Resize(short_side_size, interpolation="bilinear"),
            video_transforms.CenterCrop(size=(crop_size, crop_size)),
            volume_transforms.ClipToTensor(),
            video_transforms.Normalize(mean=normalize[0], std=normalize[1]),
        ])
        self.random_horizontal_flip = random_horizontal_flip
        self.random_resize_aspect_ratio = random_resize_aspect_ratio
        self.random_resize_scale = random_resize_scale
        self.auto_augment = auto_augment
        self.motion_shift = motion_shift
        self.crop_size = crop_size
        self.normalize = torch.tensor(normalize)
        self.autoaug_transform = video_transforms.create_random_augment(
            input_size=(crop_size, crop_size), auto_augment="rand-m7-n4-mstd0.5-inc1", interpolation="bicubic")
        self.spatial_transform = (
            video_transforms.random_resized_crop_with_shift if motion_shift else video_transforms.random_resized_crop)
        self.reprob = reprob
        self.erase_transform = RandomErasing(reprob, mode="pixel", max_count=1, num_splits=1, device="cpu")

    def __call__(self, buffer):
        if not self.training:
            return [self.eval_transform(buffer)]
        buffer = [transforms.ToPILImage()(frame) for frame in buffer]
        if self.auto_augment:
            buffer = self.autoaug_transform(buffer)
        buffer = [transforms.ToTensor()(img) for img in buffer]
        buffer = torch.stack(buffer)  # T C H W
        buffer = buffer.permute(0, 2, 3, 1)  # T H W C
        buffer = tensor_normalize(buffer, self.normalize[0], self.normalize[1])
        buffer = buffer.permute(3, 0, 1, 2)  # T H W C -> C T H W
        buffer = self.spatial_transform(images=buffer, target_height=self.crop_size, target_width=self.crop_size,
                                        scale=self.random_resize_scale, ratio=self.random_resize_aspect_ratio)
        if self.random_horizontal_flip:
            buffer, _ = video_transforms.horizontal_flip(0.5, buffer)
        if self.reprob > 0:
            buffer = buffer.permute(1, 0, 2, 3)
            buffer = self.erase_transform(buffer)
            buffer = buffer.permute(1, 0, 2, 3)
        return [buffer]


class EvalVideoTransform(object):

    def __init__(self, num_views_per_clip=1, short_side_size=224,
                 normalize=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
        self.views_per_clip = num_views_per_clip
        self.short_side_size = short_side_size
        self.spatial_resize = video_transforms.Resize(short_side_size, interpolation="bilinear")
        self.to_tensor = video_transforms.Compose([
            volume_transforms.ClipToTensor(),
            video_transforms.Normalize(mean=normalize[0], std=normalize[1]),
        ])

    def __call__(self, buffer):
        buffer = np.array(self.spatial_resize(buffer))
        T, H, W, C = buffer.shape
        num_views = self.views_per_clip
        side_len = self.short_side_size
        spatial_step = (max(H, W) - side_len) // (num_views - 1)
        all_views = []
        for i in range(num_views):
            start = i * spatial_step
            if H > W:
                view = buffer[:, start: start + side_len, :, :]
            else:
                view = buffer[:, :, start: start + side_len, :]
            view = self.to_tensor(view)
            all_views.append(view)
        return all_views


def make_transforms(training, num_views_per_clip, crop_size=256, **kw):
    """utils.make_transforms with eval.py make_dataloader's settings (PROBE_DATA) unless overridden."""
    a = {**PROBE_DATA, **kw}
    if not training and num_views_per_clip > 1:
        return EvalVideoTransform(num_views_per_clip=num_views_per_clip, short_side_size=crop_size,
                                  normalize=a["normalize"])
    return VideoTransform(training=training, crop_size=crop_size, **a)
