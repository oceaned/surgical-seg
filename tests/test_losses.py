import torch

from surgseg.losses import build_loss


def test_confident_right_beats_confident_wrong():
    loss_fn = build_loss()
    labels = torch.tensor([[[0, 1]]])
    right = torch.tensor([[[[9.0, 0.0]], [[0.0, 9.0]]]])
    wrong = torch.tensor([[[[0.0, 9.0]], [[9.0, 0.0]]]])
    assert loss_fn(right, labels) < 0.01 < 1 < loss_fn(wrong, labels)


def test_ignored_pixels_do_not_count():
    loss_fn = build_loss(ignore_index=255)
    labels = torch.tensor([[[0, 255]]])
    a = torch.tensor([[[[9.0, 0.0]], [[0.0, 0.0]]]])
    b = torch.tensor([[[[9.0, -50.0]], [[0.0, 50.0]]]])   # only the ignored pixel differs
    assert torch.isclose(loss_fn(a, labels), loss_fn(b, labels))


def test_class_weights_are_accepted():
    loss_fn = build_loss(class_weights=[1.0, 2.0])
    labels = torch.tensor([[[0, 1]]])
    assert loss_fn(torch.zeros(1, 2, 1, 2), labels).item() > 0