from pathlib import Path

import cv2
import numpy as np

def paint_odd_codes(mask_path, out_path):
    """
    Save [original | 255 in green, 0 in red] side by side image for the given mask path.
    """
    mask_path = Path(mask_path)
    image_path = mask_path.with_name(mask_path.name.replace("_watershed_mask", ""))

    img = cv2.imread(str(image_path))
    ws = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)[:, :, 0]

    shown = img.copy()
    shown[ws == 255] = [0, 255, 0]  # green
    shown[ws == 0] = [255, 0, 255]  # magenta
    cv2.imwrite(str(out_path), np.hstack([img, shown]))

    ys, xs = np.nonzero(ws == 0)
    if len(ys) > 0:
        print(f"  code 0: {len(ys)} pixels, rows {ys.min()}-{ys.max()}, cols {xs.min()}-{xs.max()}")
        y0, y1 = max(ys.min() - 20, 0), ys.max() + 20
        x0, x1 = max(xs.min() - 20, 0), xs.max() + 20
        zoom = shown[y0:y1, x0:x1]
        zoom = cv2.resize(zoom, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_path).replace(".png", "_zoom0.png"), zoom)


frames = [
    "data/raw/cholecseg8k/video01/video01_00400/frame_400_endo_watershed_mask.png",
    "data/raw/cholecseg8k/video43/video43_00387/frame_387_endo_watershed_mask.png",
    "data/raw/cholecseg8k/video52/video52_02826/frame_2826_endo_watershed_mask.png",
]

out_dir = Path("outputs/odd_codes")
out_dir.mkdir(parents=True, exist_ok=True)
for f in frames:
    out = out_dir / (Path(f).parent.name + ".png")
    paint_odd_codes(f, out)
    print(f"Saved {out} for {f}")

