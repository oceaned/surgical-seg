"""Image + label transforms with OpenCV."""

import cv2
import numpy as np
import random

from typing import Any

IMAGENET_MEAN = (0.485, 0.456, 0.406)   # RGB
IMAGENET_STD = (0.229, 0.224, 0.225)

def resize_pair(image, label, size):
    """
    Resize an image (linear) and its label (nearest) to 
    size = (width, height).
    """
    if image.shape[:2] != label.shape[:2]:
        raise ValueError(f"Image {image.shape[:2]} and label {label.shape[:2]} sizes differ")
    width, height = size
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    label = cv2.resize(label, (width, height), interpolation=cv2.INTER_NEAREST)
    return image, label


def normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    RGB uint8 image -> float32 image: (x / 255 - mean) / std, per channel.
    """
    image = image.astype(np.float32) / 255.0
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    return (image - mean) / std


def hflip(image, label):
    """
    Mirror left-right: image and label together.
    """
    return cv2.flip(image, 1), cv2.flip(label, 1)


def rotate(image, label, angle, ignore_index=255):
    """
    Rotate by `angle` degrees around the centre. Corners that come in from
    outside become black in the image and ignore_index in the label.
    """
    h, w = label.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    label = cv2.warpAffine(label, M, (w, h), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=ignore_index)
    return image, label


def brightness_contrast(image, alpha, beta):
    """
    image * alpha + beta (alpha = contrast, beta = brightness). Image only.
    """
    out = image.astype(np.float32) * alpha + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def blur(image, k):
    """
    Gaussian blur with a k x k kernel (k odd). Image only.
    """
    return cv2.GaussianBlur(image, (k, k), 0)


def augment(image, label, ignore_index=255, rng: Any = random,
            hflip_p=0.5, 
            rotate_p=0.5, max_angle=10,
            bc_p=0.5, contrast=0.15, brightness=20,
            blur_p=0.2, blur_kernels=(3, 5)):
    """Random training augmentation of an (image, label) pair.

    *_p       probability of applying each augmentation (0 = never, 1 = always)
    max_angle rotation drawn from [-max_angle, +max_angle] degrees
    contrast  alpha drawn from [1 - contrast, 1 + contrast]
    brightness beta drawn from [-brightness, +brightness] (0-255 scale)
    """
    if rng.random() < hflip_p:
        image, label = hflip(image, label)
    if rng.random() < rotate_p:
        image, label = rotate(image, label, rng.uniform(-max_angle, max_angle), ignore_index)
    if rng.random() < bc_p:
        alpha = rng.uniform(1 - contrast, 1 + contrast)
        beta = rng.uniform(-brightness, brightness)
        image = brightness_contrast(image, alpha, beta)
    if rng.random() < blur_p:
        image = blur(image, rng.choice(blur_kernels))
    return image, label