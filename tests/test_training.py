import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from surgseg.losses import build_loss
from surgseg.training import evaluate, set_seed, train_one_epoch

CPU = torch.device("cpu")


def tiny_problem():
    """A one-layer model and 4 small images: class 1 where the first channel is positive."""
    set_seed(0)
    images = torch.randn(4, 3, 8, 8)
    labels = (images[:, 0] > 0).long()
    labels[:, 0, :] = 255                       # one ignored row of 8 pixels per image
    model = nn.Conv2d(3, 2, kernel_size=1)      # 2 classes
    return model, DataLoader(TensorDataset(images, labels), batch_size=2)


def test_training_lowers_the_loss():
    model, loader = tiny_problem()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    losses = [train_one_epoch(model, loader, build_loss(), optimizer, CPU) for _ in range(10)]
    assert losses[-1] < losses[0] / 2


def test_evaluate_counts_pixels_and_does_not_change_the_model():
    model, loader = tiny_problem()
    before = model.weight.clone()
    loss, cm = evaluate(model, loader, build_loss(), CPU, num_classes=2)
    assert loss > 0
    assert cm.matrix.sum() == 4 * (64 - 8)      # every pixel except the ignored ones
    assert torch.equal(model.weight, before)


def test_same_seed_gives_the_same_numbers():
    set_seed(0)
    a = torch.rand(3)
    set_seed(0)
    assert torch.equal(a, torch.rand(3))