# Third-party notices and credits

`recognition_module` contains or uses the work of others. This file lists each part, its licence and how to cite it.
Our own code is MIT (`LICENSE`). **All model weights are CC BY-NC-SA 4.0** (see `README.md`, "Licences").

## Code included in this repository

| Part | Files | Licence | Credit / paper |
|---|---|---|---|
| **EfficientGCN** | `src/model/*` (network); the training utilities that came with it: `src/scheduler/lr_schedulers.py`, `src/utils.py`, `src/reader/ntu_reader.py`, `src/reader/transformer.py`. These files carry no header; they match the layout of the authors' repository and were added to this project by Ali Haider. | MIT, Copyright (c) 2021 Yi-Fan Song (full text in `LICENSE`) | Y.-F. Song, Z. Zhang, C. Shan, L. Wang, "Constructing Stronger and Faster Baselines for Skeleton-based Action Recognition", IEEE TPAMI, 2022. Code: https://github.com/yfsong0709/EfficientGCNv1 |
| **CTR-GCN** (port) | `src/research/models/ctrgcn.py` | **CC BY-NC 4.0** (https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with credit. Its non-commercial terms also apply to `final_ctrgcn_*.pt`. | Y. Chen, Z. Zhang, C. Yuan, B. Li, Y. Deng, W. Hu, "Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition", ICCV 2021. Code: https://github.com/Uason-Chen/CTR-GCN |
| **ST-GCN** (port) | `src/research/models/stgcn.py` | BSD 2-Clause, Copyright (c) 2018 Multimedia Laboratory, CUHK (full text in the file header) | S. Yan, Y. Xiong, D. Lin, "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition", AAAI 2018. Code: https://github.com/yysijie/st-gcn (commit 221c0e1) |
| **V-JEPA 2** (probe, schedules, video transforms, frame sampling) | `src/research/vjepa2/*` (credit and full MIT text in `src/research/vjepa2/__init__.py`) | MIT, Copyright (c) Meta Platforms, Inc. and affiliates | M. Assran, A. Bardes, D. Fan, Q. Garrido, R. Howes, M. Komeili, M. Muckley, A. Rizvi, C. Roberts, K. Sinha, A. Zholus et al., "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", arXiv:2506.09985, 2025. Code: https://github.com/facebookresearch/vjepa2 (commit 204698b) |

## Models and data used but NOT included

| Part | Licence | How to get it | Credit / paper |
|---|---|---|---|
| **V-JEPA 2 ViT-L encoder** (`facebook/vjepa2-vitl-fpc64-256`, revision `b3c1679b`) | MIT (model card) | downloaded from Hugging Face by `scripts/vjepa2_features.py` | Assran et al. 2025 (above) |
| **MediaPipe** and **Pose Landmarker heavy** (`pose_landmarker_heavy.task`, float16, version 1) | Apache 2.0 | `scripts/download_models.py` (from Google, SHA-256 checked) | C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines", arXiv:1906.08172, 2019; V. Bazarevsky et al., "BlazePose: On-device Real-time Body Pose Tracking", arXiv:2006.10204, 2020 |
| **Kaggle "Workout/Exercises Video"** (Hasyim Abdillah) | CC BY-NC-SA 4.0 | https://www.kaggle.com/datasets/hasyimabdillah/workoutfitness-video | dataset page (uploader: Hasyim Abdillah, version 5, 2023-03-10) |
| **Fit3D** (evaluation only) | non-commercial research licence, no redistribution | request access at https://fit3d.imar.ro | M. Fieraru, M. Zanfir, S. C. Pirlea, V. Olaru, C. Sminchisescu, "AIFit: Automatic 3D Human-Interpretable Feedback Models for Fitness Training", CVPR 2021 |
| YouTube / Instagram clips | owned by their creators | not available from us | - |
| **CFRep** clips (training of final B1) | **not confirmed**; the final B1 weights stay private until it is | not available from us | - |
| Python packages (`requirements.txt`) | each under its own licence | `pip` | - |

## Team credits (code written by project members other than the module author)

Commit authors are from the source repository's git history.

| Author (GitHub) | Files in `recognition_module` |
|---|---|
| **Ali Haider** (`Ale-ey`) | original EfficientGCN pipeline and configuration: `configs/3001.yaml`, `src/__init__.py`, `src/model/*`, `src/scheduler/*`, `src/utils.py`, `src/reader/*` (incl. `gym_reader.py`), `src/pipeline/{__init__,extract_frames,extract_all_exercises,build_metadata,download_model}.py`; co-author of `src/pipeline/{extract_all_skeletons,extract_frame_skeletons,make_relative_coords}.py`; the original `LICENSE` file. He also downloaded and prepared the Kaggle dataset. |
| **ekhdaisolabellatev-eng** | `src/dataset/{__init__,feeder_gym,graphs}.py`; co-author of `src/pipeline/extract_frame_skeletons.py` |
| **Rimsha Mahmood** (`rimsha-hue`) | everything else in `recognition_module` (research pipeline, comparisons, evaluation, inference API, server changes, reports), and changes to the co-authored files above |
