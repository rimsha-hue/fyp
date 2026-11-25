"""Body-only skeleton layout for MediaPipe Pose (Stage 3).

The 33-point MediaPipe layout has 11 face points and no mid-hip joint. This
layout keeps the body, adds two virtual joints (mid_hip = centre/root,
mid_shoulder = neck), keeps the nose as a single head point, and can optionally
add the hand points (index, pinky, thumb) that help separate grips
(e.g. barbell vs hammer curl).

Every joint has a parent (tree rooted at mid_hip), so bone vectors are
well-defined and only the root has a zero-length "bone".

`BodyGraph` exposes the same attributes as src/dataset/graphs.Graph
(num_node, inward, connect_joint, center, parts, A) and reuses its adjacency
code, so it can be plugged into EfficientGCN later without editing graphs.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# MediaPipe Pose landmark indices
MP = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}
# virtual joints = mean of these MediaPipe landmarks
VIRTUAL = {
    "mid_hip": ("left_hip", "right_hip"),
    "mid_shoulder": ("left_shoulder", "right_shoulder"),
}

# (joint, parent); order defines the output joint index
_BODY = [
    ("mid_hip", "mid_hip"),            # root / centre
    ("left_hip", "mid_hip"), ("right_hip", "mid_hip"),
    ("left_knee", "left_hip"), ("right_knee", "right_hip"),
    ("left_ankle", "left_knee"), ("right_ankle", "right_knee"),
    ("left_heel", "left_ankle"), ("right_heel", "right_ankle"),
    ("left_foot_index", "left_ankle"), ("right_foot_index", "right_ankle"),
    ("mid_shoulder", "mid_hip"),       # spine
    ("left_shoulder", "mid_shoulder"), ("right_shoulder", "mid_shoulder"),
    ("left_elbow", "left_shoulder"), ("right_elbow", "right_shoulder"),
    ("left_wrist", "left_elbow"), ("right_wrist", "right_elbow"),
]
_HEAD = [("nose", "mid_shoulder")]
_HANDS = [
    ("left_index", "left_wrist"), ("right_index", "right_wrist"),
    ("left_pinky", "left_wrist"), ("right_pinky", "right_wrist"),
    ("left_thumb", "left_wrist"), ("right_thumb", "right_wrist"),
]


@dataclass
class BodyLayout:
    include_head: bool = True
    include_hands: bool = False
    names: list[str] = field(init=False)
    parent: np.ndarray = field(init=False)
    center: int = field(init=False)

    def __post_init__(self):
        spec = list(_BODY)
        if self.include_head:
            spec += _HEAD
        if self.include_hands:
            spec += _HANDS
        self.names = [j for j, _ in spec]
        idx = {n: i for i, n in enumerate(self.names)}
        self.parent = np.array([idx[p] for _, p in spec], dtype=np.int64)
        self.center = idx["mid_hip"]

    # ---------------------------------------------------------------- basics
    @property
    def num_joints(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def edges(self) -> list[tuple[int, int]]:
        """(child, parent) bones, root excluded."""
        return [(i, int(p)) for i, p in enumerate(self.parent) if i != p]

    @property
    def lr_pairs(self) -> list[tuple[int, int]]:
        pairs = []
        for i, n in enumerate(self.names):
            if n.startswith("left_"):
                pairs.append((i, self.names.index("right_" + n[5:])))
        return pairs

    @property
    def mirror_perm(self) -> np.ndarray:
        """Joint permutation that swaps left and right."""
        perm = np.arange(self.num_joints)
        for a, b in self.lr_pairs:
            perm[a], perm[b] = b, a
        return perm

    @property
    def parts(self) -> list[list[int]]:
        groups = {
            "torso": ["mid_hip", "left_hip", "right_hip", "mid_shoulder",
                      "left_shoulder", "right_shoulder"] + (["nose"] if self.include_head else []),
            "left_arm": ["left_shoulder", "left_elbow", "left_wrist"],
            "right_arm": ["right_shoulder", "right_elbow", "right_wrist"],
            "left_leg": ["left_hip", "left_knee", "left_ankle", "left_heel", "left_foot_index"],
            "right_leg": ["right_hip", "right_knee", "right_ankle", "right_heel",
                          "right_foot_index"],
        }
        if self.include_hands:
            groups["left_arm"] += ["left_index", "left_pinky", "left_thumb"]
            groups["right_arm"] += ["right_index", "right_pinky", "right_thumb"]
        return [[self.index(n) for n in g] for g in groups.values()]

    # ----------------------------------------------------------- conversion
    def from_mediapipe(self, x: np.ndarray) -> np.ndarray:
        """(..., 33, C) MediaPipe array -> (..., V, C) in this layout.

        Virtual joints are means of their source landmarks. NaN (missing)
        propagates, so missing frames stay missing."""
        if x.shape[-2] != 33:
            raise ValueError(f"expected 33 MediaPipe landmarks, got {x.shape[-2]}")
        out = []
        for n in self.names:
            if n in VIRTUAL:
                a, b = VIRTUAL[n]
                out.append(0.5 * (x[..., MP[a], :] + x[..., MP[b], :]))
            else:
                out.append(x[..., MP[n], :])
        return np.stack(out, axis=-2)

    def bones(self, y: np.ndarray) -> np.ndarray:
        """(..., V, C) -> bone vectors joint - parent (root row is zero)."""
        return y - y[..., self.parent, :]

    def adjacency(self) -> np.ndarray:
        """Symmetric 0/1 adjacency without self loops."""
        A = np.zeros((self.num_joints, self.num_joints), dtype=np.float32)
        for i, p in self.edges:
            A[i, p] = A[p, i] = 1.0
        return A


def body_graph(include_head: bool = True, include_hands: bool = False,
               max_hop: int = 1, dilation: int = 1):
    """EfficientGCN-compatible graph object for the body-only layout.

    Reuses src/dataset/graphs.Graph's spatial partitioning (root / close /
    further, centre = mid_hip) without modifying that file."""
    from src.dataset.graphs import Graph

    layout = BodyLayout(include_head, include_hands)

    class BodyGraph(Graph):
        def __init__(self):  # noqa: D401  (do not call Graph.__init__)
            self.dataset = "gym-body"
            self.max_hop, self.dilation = max_hop, dilation
            self.layout = layout
            self.num_node = layout.num_joints
            self.self_link = [(i, i) for i in range(self.num_node)]
            self.inward = layout.edges
            self.outward = [(j, i) for (i, j) in self.inward]
            self.neighbor = self.inward + self.outward
            self.connect_joint = layout.parent.copy()
            self.center = layout.center
            self.parts = layout.parts
            self.A = self.get_adjacency_matrix()

    return BodyGraph()
