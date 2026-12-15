"""Image + label transforms with OpenCV."""

import cv2
import numpy as np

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