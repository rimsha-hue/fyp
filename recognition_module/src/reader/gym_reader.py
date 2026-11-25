"""
Convert gym relative skeletons into EfficientGCN .npy + .pkl files.

Reads:
  gym_skeleton/output/skeletons_rel/<exercise>/<video>/relative.npy  (T, 33, 3)

Writes:
  effgcn_cam/data/npy_dataset/original/gym-xsub/{train,eval}_data.npy
  effgcn_cam/data/npy_dataset/original/gym-xsub/{train,eval}_label.pkl

Also writes a conversion report for documentation:
  gym_skeleton/docs/conversion_report.json
  gym_skeleton/docs/conversion_report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .. import utils as U


class Gym_Reader:
    def __init__(
        self,
        args,
        root_folder,
        transform,
        skeletons_rel_path,
        metadata_csv=None,
        max_frame=300,
        train_ratio=0.8,
        min_pose_ratio=0.3,
        seed=1,
        **kwargs,
    ):
        self.dataset = args.dataset
        self.progress_bar = not args.no_progress_bar
        self.transform = transform  # ignored; relative already applied
        self.skeletons_rel_path = Path(skeletons_rel_path)
        self.metadata_csv = Path(metadata_csv) if metadata_csv else None
        self.max_channel = 3
        self.max_frame = int(max_frame)
        self.max_joint = 33
        self.max_person = 1
        self.train_ratio = float(train_ratio)
        self.min_pose_ratio = float(min_pose_ratio)
        self.seed = int(seed)

        if self.transform:
            self.out_path = "{}/transformed/{}".format(root_folder, self.dataset)
        else:
            self.out_path = "{}/original/{}".format(root_folder, self.dataset)
        U.create_folder(self.out_path)

        # Resolve docs path relative to FYP if possible
        self.docs_dir = Path(skeletons_rel_path).resolve().parents[1] / "docs"
        self.docs_dir.mkdir(parents=True, exist_ok=True)

    def _list_samples(self):
        samples = []
        exercises = sorted(p for p in self.skeletons_rel_path.iterdir() if p.is_dir())
        class_names = [p.name for p in exercises]
        class_to_id = {name: i for i, name in enumerate(class_names)}

        for ex_dir in exercises:
            label = class_to_id[ex_dir.name]
            for video_dir in sorted(p for p in ex_dir.iterdir() if p.is_dir()):
                npy = video_dir / "relative.npy"
                if not npy.exists():
                    continue
                samples.append(
                    {
                        "path": str(npy),
                        "exercise": ex_dir.name,
                        "video": video_dir.name,
                        "label": label,
                        "name": f"{ex_dir.name}/{video_dir.name}",
                    }
                )
        return samples, class_names

    def _load_clip(self, npy_path: str) -> tuple[np.ndarray, int, float]:
        """
        Load (T,33,3) relative coords -> (C,T,V,M)=(3,max_frame,33,1)
        Returns data, seq_len, pose_ratio
        """
        arr = np.load(npy_path).astype(np.float32)  # (T, 33, 3)
        if arr.ndim != 3 or arr.shape[1] != 33 or arr.shape[2] != 3:
            raise ValueError(f"Bad relative.npy shape {arr.shape} at {npy_path}")

        T = arr.shape[0]
        # pose frame: any non-zero joint
        nonzero = np.any(np.abs(arr) > 1e-8, axis=(1, 2))
        pose_ratio = float(nonzero.mean()) if T > 0 else 0.0

        # pad / crop to max_frame
        if T >= self.max_frame:
            # uniform sample
            idx = np.linspace(0, T - 1, self.max_frame).astype(np.int32)
            arr = arr[idx]
            seq_len = self.max_frame
        else:
            pad = np.zeros((self.max_frame - T, 33, 3), dtype=np.float32)
            # repeat last valid frame into pad (common skeleton practice)
            if T > 0:
                pad[:] = arr[-1]
            arr = np.concatenate([arr, pad], axis=0)
            seq_len = T

        # (T,V,C) -> (C,T,V,M)
        data = np.transpose(arr, (2, 0, 1))[..., None]  # (3, max_frame, 33, 1)
        return data, int(seq_len), pose_ratio

    def _split(self, samples):
        by_class = defaultdict(list)
        for s in samples:
            by_class[s["label"]].append(s)

        rng = random.Random(self.seed)
        train, eval_ = [], []
        for label, items in sorted(by_class.items()):
            items = list(items)
            rng.shuffle(items)
            n_train = max(1, int(round(len(items) * self.train_ratio)))
            if len(items) == 1:
                n_train = 1
            if n_train >= len(items) and len(items) > 1:
                n_train = len(items) - 1
            train.extend(items[:n_train])
            eval_.extend(items[n_train:])
        return train, eval_

    def gendata(self, phase, samples, class_names):
        data_list = []
        paths = []
        labels = []
        seq_lens = []
        skipped = []

        iterator = tqdm(samples, desc=f"gym-{phase}") if self.progress_bar else samples
        for s in iterator:
            try:
                data, seq_len, pose_ratio = self._load_clip(s["path"])
            except Exception as exc:  # noqa: BLE001
                skipped.append({**s, "reason": str(exc)})
                continue
            if pose_ratio < self.min_pose_ratio:
                skipped.append({**s, "reason": f"low_pose_ratio={pose_ratio:.3f}"})
                continue
            data_list.append(data)
            paths.append(s["name"])
            labels.append(s["label"])
            seq_lens.append(seq_len)

        if not data_list:
            raise RuntimeError(f"No valid samples for phase={phase}")

        out = np.stack(data_list, axis=0)  # (N, C, T, V, M)
        np.save("{}/{}_data.npy".format(self.out_path, phase), out)
        with open("{}/{}_label.pkl".format(self.out_path, phase), "wb") as f:
            pickle.dump((paths, labels, seq_lens), f)

        return {
            "phase": phase,
            "num_samples": int(out.shape[0]),
            "shape": list(out.shape),
            "skipped": skipped,
            "class_hist": {
                class_names[i]: int(sum(1 for y in labels if y == i))
                for i in range(len(class_names))
            },
        }

    def start(self):
        logging.info("Gym relative path: {}".format(self.skeletons_rel_path))
        samples, class_names = self._list_samples()
        logging.info("Found {} videos across {} classes".format(len(samples), len(class_names)))

        # filter by pose ratio after load is in gendata; pre-split on all files
        train_s, eval_s = self._split(samples)
        train_info = self.gendata("train", train_s, class_names)
        eval_info = self.gendata("eval", eval_s, class_names)

        # class map
        class_map = {name: i for i, name in enumerate(class_names)}
        with open("{}/class_map.json".format(self.out_path), "w", encoding="utf-8") as f:
            json.dump(class_map, f, indent=2)

        report = {
            "dataset": self.dataset,
            "out_path": self.out_path,
            "max_frame": self.max_frame,
            "joints": self.max_joint,
            "persons": self.max_person,
            "coord_type": "relative (mid-hip / torso) from skeletons_rel",
            "train_ratio": self.train_ratio,
            "seed": self.seed,
            "num_classes": len(class_names),
            "class_map": class_map,
            "train": {
                "num_samples": train_info["num_samples"],
                "shape": train_info["shape"],
                "class_hist": train_info["class_hist"],
                "num_skipped": len(train_info["skipped"]),
            },
            "eval": {
                "num_samples": eval_info["num_samples"],
                "shape": eval_info["shape"],
                "class_hist": eval_info["class_hist"],
                "num_skipped": len(eval_info["skipped"]),
            },
            "skipped_samples": train_info["skipped"] + eval_info["skipped"],
            "tensor_layout": "N,C,T,V,M = samples, xyz, frames, joints, persons",
            "next_features": "EfficientGCN feeder builds J (joint), V (slow/fast velocity), B (bone+angle) with inputs=JVB",
        }

        report_json = self.docs_dir / "conversion_report.json"
        report_md = self.docs_dir / "conversion_report.md"
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        md = [
            "# Gym → EfficientGCN Conversion Report",
            "",
            f"- **Dataset:** `{self.dataset}`",
            f"- **Output:** `{self.out_path}`",
            f"- **Coords:** relative (mid-hip origin, torso scale)",
            f"- **Tensor:** `(N, C, T, V, M)` = samples × xyz × {self.max_frame} × 33 × 1",
            f"- **Classes:** {len(class_names)}",
            f"- **Train samples:** {train_info['num_samples']}  |  **Eval samples:** {eval_info['num_samples']}",
            f"- **Skipped:** {len(report['skipped_samples'])}",
            "",
            "## Class map",
            "",
            "| id | exercise |",
            "|----|----------|",
        ]
        for name, i in class_map.items():
            md.append(f"| {i} | {name} |")
        md.extend(
            [
                "",
                "## Train class counts",
                "",
                "| exercise | count |",
                "|----------|------:|",
            ]
        )
        for name, c in train_info["class_hist"].items():
            md.append(f"| {name} | {c} |")
        md.extend(
            [
                "",
                "## Eval class counts",
                "",
                "| exercise | count |",
                "|----------|------:|",
            ]
        )
        for name, c in eval_info["class_hist"].items():
            md.append(f"| {name} | {c} |")
        md.extend(
            [
                "",
                "## Notes for results documentation",
                "",
                "- Bone length, bone angles, slow/fast velocity are **not** precomputed files.",
                "- They are built at train time by `NTU_Feeder`/`Gym_Feeder` when `inputs: JVB`.",
                "- Raw image joints remain under `output/skeletons/` for visualization only.",
                "",
            ]
        )
        report_md.write_text("\n".join(md), encoding="utf-8")
        logging.info("Wrote report: {}".format(report_json))
        logging.info("Wrote report: {}".format(report_md))
