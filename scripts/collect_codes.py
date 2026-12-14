from collections import Counter
from pathlib import Path

import cv2  
import numpy as np

root = Path("data/raw/cholecseg8k")

pixel_counts = Counter()  # code -> total pixels over all sampled frames
frame_counts = Counter()  # code -> number of frames where code appears
n_frames = 0 
unusual = [] # list of (path, n_255, has_zero) for unusual frames

for video in sorted(p for p in root.iterdir() if p.is_dir()): 
    for clip in sorted(p for p in video.iterdir() if p.is_dir()):
        masks = sorted(clip.glob("*_endo_watershed_mask.png"))
        path = masks[0] if masks else None 
        m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[:, :, 0] if path else None
        values, counts = np.unique(m, return_counts=True) if m is not None else ([], [])
        n_255 = int(counts[values == 255].sum())
        if n_255 != 2664 or 0 in values:
            unusual.append((path, n_255, 0 in values))
        for v, c in zip(values, counts):
            pixel_counts[int(v)] += int(c)
            frame_counts[int(v)] += 1
        n_frames += 1

total = sum(pixel_counts.values())
print(f"{n_frames} frames sampled, {len(pixel_counts)} codes found, {total} total pixels")
for code in sorted(pixel_counts):
    share = pixel_counts[code] / total
    print(f"{code:>4}  {share:10.2%}  {frame_counts[code]:>4} / {n_frames}")

print(f"\n{len(unusual)} unusual frames:")
for path, n_255, has_0 in unusual:
    print(f"  255-pixels={n_255:>6}  code0={has_0}  {path}")

