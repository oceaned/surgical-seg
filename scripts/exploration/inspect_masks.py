from pathlib import Path
import cv2
import numpy as np

# One frame
clip = Path("data/raw/cholecseg8k/video01/video01_00080")
frame = "frame_80"

files = {
    "image": clip / f"{frame}_endo.png",
    "color": clip / f"{frame}_endo_color_mask.png",
    "annotation": clip / f"{frame}_endo_mask.png",
    "watershed": clip / f"{frame}_endo_watershed_mask.png",
}

def grey_codes(path):
    """Read a mask, check it's grey, and return (codes, pixel counts)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        same = np.array_equal(img[:, :, 0], img[:, :, 1]) and np.array_equal(img[:, :, 1], img[:, :, 2])
        print(f"{path.name}: 3 channels, all equal? {same}")
        img = img[:, :, 0]
    return np.unique(img, return_counts=True)

for name in ["watershed", "annotation"]:
    print(f"Reading {name} mask: {files[name]}")
    codes, counts = grey_codes(files[name])
    print(f"{name}: {codes}, counts: {counts}")

print()
c = cv2.imread(str(files["color"]), cv2.IMREAD_UNCHANGED)
c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)    # so colours print in RGB
pixels = c.reshape(-1, 3)   # (409920, 3): one row per pixel
colors, count = np.unique(pixels, axis=0, return_counts=True)
for col, n in zip(colors, count):
    print(f"color: {col}, count: {n}")


img = cv2.imread(str(files["image"]))
ws = cv2.imread(str(files["watershed"]), cv2.IMREAD_UNCHANGED)[:, :, 0]
ann = cv2.imread(str(files["annotation"]), cv2.IMREAD_UNCHANGED)[:, :, 0]

where = ws ==255
print("pixels where watershed mask == 255:", np.sum(where))
unlabelled = ann == 0
print("pixels where annotation mask == 0:", np.sum(unlabelled))

shown = img.copy()
shown[where] = [0, 255, 0]  # Highlight watershed mask pixels in green (BGR)
shown[unlabelled] = [0, 0, 255]  # Highlight unlabelled pixels in red (BGR)
cv2.imwrite("outputs/code_255.png", shown)