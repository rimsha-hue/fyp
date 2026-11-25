import pickle
import numpy as np
from torch.utils.data import Dataset

LH, RH = 23, 24


class Feeder_Gym(Dataset):
    def __init__(
        self,
        data_path: str,
        label_path: str,
        inputs: str = "JVB",
        num_frame: int = 150,
        connect_joint: np.ndarray | None = None,
        debug: bool = False,
    ):
        self.data_path = data_path
        self.label_path = label_path
        self.inputs = inputs
        self.num_frame = num_frame
        self.connect_joint = connect_joint
        self.debug = debug

        self.load_data()

    def load_data(self):
        self.data = np.load(self.data_path, mmap_mode="r")  # (N, C, T, V, M)
        with open(self.label_path, "rb") as f:
            self.sample_names, self.labels, self.seq_lens = pickle.load(f)

        if self.debug:
            self.data = self.data[:32]
            self.labels = self.labels[:32]
            self.sample_names = self.sample_names[:32]
            self.seq_lens = self.seq_lens[:32]

    def __len__(self):
        return len(self.labels)

    def __iter__(self):
        return self

    def __getitem__(self, index):
        raw_data = np.array(self.data[index], dtype=np.float32)  # (C, T, V, M) = (3, T, 33, 1)
        C, T, V, M = raw_data.shape

        # Resample / pad temporal frames to self.num_frame
        if T >= self.num_frame:
            idx = np.linspace(0, T - 1, self.num_frame).astype(np.int32)
            data = raw_data[:, idx, :, :]
        else:
            pad = np.zeros((C, self.num_frame - T, V, M), dtype=np.float32)
            if T > 0:
                pad[:] = raw_data[:, -1:, :, :]
            data = np.concatenate([raw_data, pad], axis=1)

        # Build modalities: J (Joint), V (Velocity), B (Bone)
        feature_branches = []
        c, t, v, m = data.shape

        if "J" in self.inputs:
            joint = np.zeros((c * 2, t, v, m), dtype=np.float32)
            joint[:c] = data
            mid_hip = 0.5 * (data[:, :, LH, :] + data[:, :, RH, :])
            for i in range(v):
                joint[c:, :, i, :] = data[:, :, i, :] - mid_hip
            feature_branches.append(joint)

        if "V" in self.inputs:
            velocity = np.zeros((c * 2, t, v, m), dtype=np.float32)
            for i in range(max(t - 2, 0)):
                velocity[:c, i] = data[:, i + 1] - data[:, i]
                velocity[c:, i] = data[:, i + 2] - data[:, i]
            feature_branches.append(velocity)

        if "B" in self.inputs:
            bone = np.zeros((c * 2, t, v, m), dtype=np.float32)
            if self.connect_joint is not None:
                for i in range(len(self.connect_joint)):
                    bone[:c, :, i, :] = data[:, :, i, :] - data[:, :, self.connect_joint[i], :]
            bone_length = np.sqrt((bone[:c] ** 2).sum(axis=0, keepdims=True)) + 1e-4
            bone[c:] = np.arccos(np.clip(bone[:c] / bone_length, -1.0, 1.0))
            feature_branches.append(bone)

        out = np.stack(feature_branches, axis=0)  # (I, 2C, num_frame, V, M)
        label = int(self.labels[index])
        return out, label, index
