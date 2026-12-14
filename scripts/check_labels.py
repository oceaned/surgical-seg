from pathlib import Path

import cv2
import numpy as np

from surgseg.data.masks import load_mapping, build_lut, mask_to_label, colorize, read_watershed


# ---- try it on a few real frames ----
code_to_id, names, ignore, known_ignore = load_mapping("configs/class_mapping.yaml")
lut = build_lut(code_to_id, ignore)

frames = [
    "data/raw/cholecseg8k/video01/video01_00080/frame_80_endo_watershed_mask.png",
    "data/raw/cholecseg8k/video01/video01_00400/frame_400_endo_watershed_mask.png",
    "data/raw/cholecseg8k/video43/video43_00387/frame_387_endo_watershed_mask.png",
]
for f in frames:
    ws = read_watershed(f)
    label = mask_to_label(ws, lut, ignore, known_ignore)
    print(f"\n{f}   shape={label.shape} dtype={label.dtype}")
    ids, counts = np.unique(label, return_counts=True)
    for i, n in zip(ids, counts):
        print(f"  {i:>3}  {names.get(int(i), 'ignore'):<24} {n:>7}")

# ---- does the warning work? a fake mask with an unknown code 99 ----
fake = np.array([[50, 99], [21, 255]], dtype=np.uint8)
print("\nfake:", mask_to_label(fake, lut, ignore, known_ignore))


out_dir = Path("outputs/label_check")
out_dir.mkdir(parents=True, exist_ok=True)

for f in frames:
    f = Path(f)
    image_path = f.with_name(f.name.replace("_watershed_mask", ""))
    img = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    label = mask_to_label(read_watershed(f), lut, ignore, known_ignore)

    colour = colorize(label)
    overlay = cv2.addWeighted(img, 0.5, colour, 0.5, 0)
    panel = np.hstack([img, colour, overlay])

    out = out_dir / f"{f.parent.name}.png"
    cv2.imwrite(str(out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    print("saved", out)