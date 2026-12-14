from pathlib import Path

import cv2
import numpy as np

root = Path("data/raw/cholecseg8k")
codes = [5, 11, 12, 13, 21, 22, 23, 24, 25, 31, 32, 33, 50]

# 1. for each code, find a frame where it is clearly visible
best = {} # code -> (score, mask_path) where score is the fraction of pixels in the frame that have this code
for video in sorted(p for p in root.iterdir() if p.is_dir()):
    for clip in sorted(p for p in video.iterdir() if p.is_dir()):
        for path in sorted(clip.glob("*_endo_watershed_mask.png"))[::20]:
            ws = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[:, :, 0]
            for code in codes:
                share = (ws == code).mean() # fraction of pixels in the frame that have this code
                score = min(share, 0.25)  # cap at 25% to avoid frames where code is too dominant
                if score > best.get(code, (0, None))[0]:
                    best[code] = (score, path)

# 2. Save one image for each code: [original | that code highlighted]
out_dir = Path("outputs/name_codes")
out_dir.mkdir(parents=True, exist_ok=True)
for code, (score, path) in sorted(best.items()):
    image_path = path.with_name(path.name.replace("_watershed_mask", ""))
    img = cv2.imread(str(image_path))
    ws = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[:, :, 0]

    region = ws == code
    dim = (img * 0.3).astype(np.uint8)
    shown = np.where(region[:, :, None], img, dim)
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(shown, contours, -1, (0, 255, 0), 2) # draw contours in green
    cv2.putText(shown, f"code {code}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imwrite(str(out_dir / f"code_{code:02d}.png"), np.hstack([img, shown]))
    print(f"code {code:02d}: {path.parent.name}/{path.name}")
