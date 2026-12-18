"""Loss functions."""

import torch
from torch import nn


def build_loss(ignore_index=255, class_weights=None):
    """Pixel-wise cross-entropy that skips ignore pixels.

    class_weights: optional list of 13 numbers (computed from the TRAINING set only).
    """
    weight = None
    if class_weights is not None:
        weight = torch.tensor(class_weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)