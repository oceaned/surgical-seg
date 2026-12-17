import random

import numpy as np
import pytest

from surgseg.data.transforms import (augment, brightness_contrast, hflip, normalize,
                                     resize_pair, rotate)
from typing import Any


def make_pair():
    """A small fake image and a label with three regions (IDs 0, 2, 10)."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(48, 86, 3), dtype=np.uint8)
    label = np.zeros((48, 86), dtype=np.uint8)
    label[:, 43:] = 2
    label[10:30, 10:30] = 10
    return image, label


def test_resize_pair_shapes_and_values():
    image, label = make_pair()
    img2, lab2 = resize_pair(image, label, (64, 36))
    assert img2.shape == (36, 64, 3)            # (width, height) in, (height, width) out
    assert lab2.shape == (36, 64)
    assert lab2.dtype == np.uint8
    assert set(np.unique(lab2).tolist()) <= {0, 2, 10}   # no invented classes


def test_resize_pair_rejects_mismatched_sizes():
    image, label = make_pair()
    with pytest.raises(ValueError):
        resize_pair(image, label[:10], (64, 36))


def test_hflip_twice_gives_back_the_original():
    image, label = make_pair()
    img2, lab2 = hflip(*hflip(image, label))
    assert np.array_equal(img2, image) and np.array_equal(lab2, label)


def test_rotation_keeps_size_and_only_known_labels():
    image, label = make_pair()
    img2, lab2 = rotate(image, label, angle=10, ignore_index=255)
    assert img2.shape == image.shape and lab2.shape == label.shape
    assert set(np.unique(lab2).tolist()) <= {0, 2, 10, 255}
    assert (lab2 == 255).any()                  # rotated-in corners are ignored


def test_brightness_saturates_instead_of_wrapping():
    image = np.full((2, 2, 3), 250, dtype=np.uint8)
    out = brightness_contrast(image, alpha=1.0, beta=20)
    assert out.dtype == np.uint8
    assert (out == 255).all()                   # not 14 (uint8 wrap-around)


def test_augment_never_breaks_the_pair():
    image, label = make_pair()
    for seed in range(20):
        rng = random.Random(seed)
        img2, lab2 = augment(image, label, 255, rng: Any = random,
                             hflip_p=1, rotate_p=1, bc_p=1, blur_p=1)
        assert img2.shape == image.shape and lab2.shape == label.shape
        assert img2.dtype == np.uint8 and lab2.dtype == np.uint8
        assert set(np.unique(lab2).tolist()) <= {0, 2, 10, 255}


def test_normalize_white_pixel():
    white = np.full((1, 1, 3), 255, dtype=np.uint8)
    out = normalize(white)
    expected = [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]
    assert out.dtype == np.float32
    assert np.allclose(out[0, 0], expected)