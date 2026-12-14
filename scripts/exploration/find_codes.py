from pathlib import Path

import cv2

root = Path("data/raw/cholecseg8k")
code = 5                                   # change this to look for another code

for path in sorted(root.glob("*/*/*_endo_watershed_mask.png"))[::20]:
    ws = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[:, :, 0]
    share = (ws == code).mean()
    if share > 0:
        print(f"{share:6.1%}  {path.parent.name}/{path.name}")