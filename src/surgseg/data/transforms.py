"""Image + label transforms with OpenCV."""

import cv2


def resize_pair(image, label, size):
    """Resize an image (linear) and its label (nearest) to size = (width, height)."""
    if image.shape[:2] != label.shape[:2]:
        raise ValueError(f"Image {image.shape[:2]} and label {label.shape[:2]} sizes differ")
    width, height = size
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    label = cv2.resize(label, (width, height), interpolation=cv2.INTER_NEAREST)
    return image, label