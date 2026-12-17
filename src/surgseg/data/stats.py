"""Class statistics over a set of frames."""

import numpy as np

from .masks import mask_to_label, read_watershed


def class_counts(frames, lut, ignore_index, known_ignore):
    """
    Count label pixels over `frames`, at original resolution.

    Returns two arrays of length 256 (slot = label value, 255 = ignore):
      pixels       total number of pixels with that label
      frames_with  number of frames in which that label appears
    """
    pixels = np.zeros(256, dtype=np.int64)
    frames_with = np.zeros(256, dtype=np.int64)
    for f in frames:
        label = mask_to_label(read_watershed(f.watershed), lut, ignore_index, known_ignore)
        counts = np.bincount(label.ravel(), minlength=256)
        pixels += counts
        frames_with += counts > 0
    return pixels, frames_with