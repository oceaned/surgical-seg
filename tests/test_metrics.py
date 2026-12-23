import math
from pathlib import Path

import pytest
import torch

from surgseg.data.split import load_split
from surgseg.metrics import ConfusionMatrix, mean_iou

SPLIT = Path(__file__).parents[1] / "configs" / "split.yaml"

LABELS = torch.tensor([[[0, 0, 0, 0], [0, 0, 1, 255]]])
PREDICTIONS = torch.tensor([[[0, 0, 0, 0], [0, 1, 1, 2]]])


def test_iou_matches_the_hand_calculation():
    cm = ConfusionMatrix(num_classes=3)
    cm.update(PREDICTIONS, LABELS)
    assert cm.matrix.tolist() == [[5, 1, 0], [0, 1, 0], [0, 0, 0]]
    assert cm.iou()[:2].tolist() == pytest.approx([5 / 6, 1 / 2])


def test_absent_class_is_nan_and_ignored_pixels_do_not_count():
    cm = ConfusionMatrix(num_classes=3)
    cm.update(PREDICTIONS, LABELS)
    assert cm.matrix.sum() == 7             # 8 pixels, 1 ignored
    assert math.isnan(cm.iou()[2])          # class 2 predicted only on the ignored pixel


def test_two_updates_add_up():
    cm = ConfusionMatrix(num_classes=3)
    cm.update(PREDICTIONS, LABELS)
    once = cm.matrix.clone()
    cm.update(PREDICTIONS, LABELS)
    assert torch.equal(cm.matrix, 2 * once)


def test_mean_iou_uses_only_the_chosen_classes():
    iou = torch.tensor([0.8, 0.4, float("nan")])
    assert mean_iou(iou, [0, 1]) == pytest.approx(0.6)


def test_evaluable_classes_in_the_real_split_file():
    assert load_split(SPLIT)["evaluable_classes"] == [0, 1, 2, 3, 4, 5, 9, 10]