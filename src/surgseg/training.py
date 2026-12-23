"""Training and evaluation loops."""

import random

import numpy as np
import torch

from .metrics import ConfusionMatrix


def set_seed(seed):
    """Fix the random numbers of Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """
    Show every training image to the model once. Returns the average loss.
    """
    model.train()
    total_loss = 0.0
    n_images = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()              # 1. forget the previous gradients
        logits = model(images)             # 2. predict
        loss = loss_fn(logits, labels)     # 3. measure the error
        loss.backward()                    # 4. compute one gradient per weight
        optimizer.step()                   # 5. move every weight a little

        total_loss += loss.item() * len(images)
        n_images += len(images)
    return total_loss / n_images


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, num_classes):
    """Measure the model without changing it. Returns (average loss, confusion matrix)."""
    model.eval()
    total_loss = 0.0
    n_images = 0
    cm = ConfusionMatrix(num_classes)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        cm.update(logits.argmax(dim=1), labels)

        total_loss += loss_fn(logits, labels).item() * len(images)
        n_images += len(images)
    return total_loss / n_images, cm