from pathlib import Path
from surgseg.data.masks import read_watershed
import cv2

root = Path("data/raw/cholecseg8k")
code = 5                                   # change this to look for another code

for path in sorted(root.glob("*/*/*_endo_watershed_mask.png"))[::20]:
    ws = read_watershed(path)
    share = (ws == code).mean()
    if share > 0:
        print(f"{share:6.1%}  {path.parent.name}/{path.name}")