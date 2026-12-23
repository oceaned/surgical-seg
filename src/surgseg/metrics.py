"""Segmentation metrics: confusion matrix and per-class IoU."""

import torch


class ConfusionMatrix:
    """Pixel counts: matrix[t, p] = pixels of true class t predicted as class p."""

    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, predictions, labels):
        """Add one batch. Both tensors contain class IDs, shape (B, H, W)."""
        n = self.num_classes
        keep = labels != self.ignore_index
        cell = n * labels[keep] + predictions[keep]
        counts = torch.bincount(cell, minlength=n * n)
        self.matrix += counts.reshape(n, n).cpu()

    def iou(self):
        """IoU of each class; NaN for a class never labelled and never predicted."""
        intersection = self.matrix.diag()
        labelled = self.matrix.sum(dim=1)
        predicted = self.matrix.sum(dim=0)
        union = labelled + predicted - intersection
        return intersection / union


def mean_iou(iou, class_ids):
    """Average IoU over the chosen classes only."""
    return iou[class_ids].mean().item()