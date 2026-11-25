"""Class-imbalance tools (Stage 5). One method per experiment:
weighted CE (inverse frequency or effective number), class-balanced sampling,
or focal loss. Weighted CE and balanced sampling must not be combined
(double correction); `make_criterion_and_sampler` enforces that.

Counts must come from the TRAIN part of a fold only (never val/test).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler


def class_counts(labels, num_class: int) -> np.ndarray:
    return np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_class)


def inverse_frequency_weights(counts: np.ndarray) -> np.ndarray:
    c = np.maximum(counts.astype(np.float64), 1)
    w = 1.0 / c
    return w * len(c) / w.sum()                    # mean weight = 1


def effective_number_weights(counts: np.ndarray, beta: float = 0.999) -> np.ndarray:
    """Cui et al., CVPR 2019: w_c proportional to (1 - beta) / (1 - beta^n_c)."""
    c = np.maximum(counts.astype(np.float64), 1)
    w = (1 - beta) / (1 - np.power(beta, c))
    return w * len(c) / w.sum()


def balanced_sampler(labels, num_class: int, num_samples: int | None = None,
                     seed: int = 0) -> WeightedRandomSampler:
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.maximum(class_counts(labels, num_class), 1)
    w = 1.0 / counts[labels]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                 num_samples or len(labels), replacement=True, generator=g)


class FocalLoss(nn.Module):
    """Lin et al., ICCV 2017. gamma=0 and alpha=None equals cross-entropy."""

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits, target):
        logp = torch.log_softmax(logits, dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


METHODS = ("none", "weighted_ce_inv", "weighted_ce_effnum", "balanced_sampler", "focal")


def make_criterion_and_sampler(method: str, train_labels, num_class: int, seed: int = 0,
                               focal_gamma: float = 2.0, effnum_beta: float = 0.999):
    """Returns (criterion, sampler or None, info dict). Exactly one correction."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    counts = class_counts(train_labels, num_class)
    info = {"method": method, "train_counts": counts.tolist()}
    if (counts == 0).any():
        info["classes_absent_in_train"] = np.where(counts == 0)[0].tolist()
    if method == "none":
        return nn.CrossEntropyLoss(), None, info
    if method.startswith("weighted_ce"):
        w = inverse_frequency_weights(counts) if method == "weighted_ce_inv" \
            else effective_number_weights(counts, effnum_beta)
        info["weights"] = w.round(4).tolist()
        return nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32)), None, info
    if method == "balanced_sampler":
        return nn.CrossEntropyLoss(), balanced_sampler(train_labels, num_class, seed=seed), info
    return FocalLoss(focal_gamma), None, info
