import random

import cv2
import numpy as np

from surgseg.data.index import list_frames
from surgseg.data.masks import (build_lut, colorize, load_mapping, mask_to_label,
                                read_image, read_watershed)
from surgseg.data.transforms import augment, resize_pair

random.seed(0)

frame = list_frames("data/raw/cholecseg8k")[0]
code_to_id, names, ignore, known_ignore = load_mapping("configs/class_mapping.yaml")
lut = build_lut(code_to_id, ignore)

img = read_image(frame.image)
label = mask_to_label(read_watershed(frame.watershed), lut, ignore, known_ignore)
img, label = resize_pair(img, label, (512, 288))
original_ids = set(np.unique(label).tolist())

rows = []
for i in range(6):
    # a_img, a_lab = augment(img, label, ignore)
    a_img, a_lab = augment(img, label, ignore, bc_p=1.0, contrast=0.4, brightness=60,
                       blur_p=0.5, blur_kernels=(7, 9))
    ok = set(np.unique(a_lab).tolist()) <= original_ids | {ignore}
    print(f"version {i}: image {a_img.shape}, label {a_lab.shape}, only original IDs + ignore: {ok}")
    overlay = cv2.addWeighted(a_img, 0.5, colorize(a_lab), 0.5, 0)
    rows.append(np.hstack([a_img, overlay]))

grid = np.vstack(rows)
cv2.imwrite("outputs/augment_check.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
print("saved outputs/augment_check.png")