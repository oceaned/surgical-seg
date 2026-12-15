import cv2
import numpy as np

from surgseg.data.index import list_frames
from surgseg.data.masks import read_image, build_lut, load_mapping, mask_to_label, read_watershed
from surgseg.data.transforms import resize_pair, normalize

# One frame, its image and its label (class IDs)
frame = list_frames("data/raw/cholecseg8k")[0]
code_to_id, names, ignore, known_ignore = load_mapping("configs/class_mapping.yaml")
lut = build_lut(code_to_id, ignore)

img = read_image(frame.image)
label = mask_to_label(read_watershed(frame.watershed), lut, ignore, known_ignore)
print("original image:", img.shape, "  label:", label.shape)

# 1. The (width, height) trap
small = cv2.resize(img, (512, 288))
print("cv2.resize(img, (512, 288)) ->", small.shape) if small is not None else None

# 2. Two ways to resize the label
lab_linear = cv2.resize(label, (512, 288), interpolation=cv2.INTER_LINEAR)
lab_nearest = cv2.resize(label, (512, 288), interpolation=cv2.INTER_NEAREST)

print("\nIDs in original label:", np.unique(label))
print("IDs after INTER_LINEAR: ", np.unique(lab_linear))
print("IDs after INTER_NEAREST:", np.unique(lab_nearest))
print("pixels that differ between the two:", (lab_linear != lab_nearest).sum())

# 3. Resize image and label together
img2, lab2 = resize_pair(img, label, (512, 288))
print("\nresize_pair ->", img2.shape, lab2.shape, "IDs:", np.unique(lab2))

# 4. Normalise the image
rgb = read_image(frame.image)
rgb_small, _ = resize_pair(rgb, label, (512, 288))
x = normalize(rgb_small)
print("\nnormalised:", x.shape, x.dtype)
print("per-channel mean (R, G, B):", x.mean(axis=(0, 1)).round(2))
print("per-channel std  (R, G, B):", x.std(axis=(0, 1)).round(2))