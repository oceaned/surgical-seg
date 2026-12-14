from pathlib import Path

import cv2
import numpy as np
import yaml


def load_mapping(path):
    """
    Read the YAML mapping. 
    Returns (code -> id dict, id -> name dict, ignore_index, known ignore codes).
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    code_to_id = {c["code"]: c["id"] for c in cfg["classes"]}
    names = {c["id"]: c["name"] for c in cfg["classes"]}
    return code_to_id, names, cfg["ignore_index"], cfg["known_ignore_codes"]

def build_lut(code_to_id, ignore_index):
    """
    Build a 256-slot lookup table for mask conversion.
    lut[code] = class ID, ignore_index for unknown codes.
    """
    lut = np.full(256, ignore_index, dtype=np.uint8)
    for code, class_id in code_to_id.items():
        lut[code] = class_id
    return lut


def mask_to_label(mask, lut, ignore_index, known_ignore_codes):
    """
    Convert a watershed mask to a label image.
    Watershed mask (H x W or H x W x 3) -> H x W array of class IDs.
    """
    if mask.ndim == 3:
        mask = mask[:, :, 0]               # channels are identical
    label = lut[mask]

    # Unknown code = became "ignore" but is not one of the codes we expect to ignore
    unknown = (label == ignore_index) & ~np.isin(mask, known_ignore_codes)
    if unknown.any():
        print(f"WARNING: {unknown.sum()} pixels with unexpected codes {np.unique(mask[unknown])}")
    return label

# My own palette: one RGB colour per class ID (not the dataset's colours)
PALETTE = np.array([
    [0, 0, 0],        # 0  Black Background
    [141, 211, 199],  # 1  Abdominal Wall
    [128, 0, 64],     # 2  Liver
    [190, 186, 218],  # 3  Gastrointestinal Tract
    [255, 237, 111],  # 4  Fat
    [0, 200, 255],    # 5  Grasper
    [253, 180, 98],   # 6  Connective Tissue
    [220, 20, 20],    # 7  Blood
    [0, 160, 0],      # 8  Cystic Duct
    [255, 0, 255],    # 9  L-hook Electrocautery
    [150, 255, 60],   # 10 Gallbladder
    [30, 60, 200],    # 11 Hepatic Vein
    [160, 110, 40],   # 12 Liver Ligament
], dtype=np.uint8)


def colorize(label, palette=PALETTE):
    """H x W class IDs -> H x W x 3 RGB image. Ignore (255) is white."""
    lut = np.full((256, 3), 255, dtype=np.uint8)   # 256 colours, all white
    lut[: len(palette)] = palette                  # first 13 = my palette
    return lut[label]

# ---- try it on a few real frames ----
code_to_id, names, ignore, known_ignore = load_mapping("configs/class_mapping.yaml")
lut = build_lut(code_to_id, ignore)

frames = [
    "data/raw/cholecseg8k/video01/video01_00080/frame_80_endo_watershed_mask.png",
    "data/raw/cholecseg8k/video01/video01_00400/frame_400_endo_watershed_mask.png",
    "data/raw/cholecseg8k/video43/video43_00387/frame_387_endo_watershed_mask.png",
]
for f in frames:
    ws = cv2.imread(f, cv2.IMREAD_UNCHANGED)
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
    label = mask_to_label(cv2.imread(str(f), cv2.IMREAD_UNCHANGED), lut, ignore, known_ignore)

    colour = colorize(label)
    overlay = cv2.addWeighted(img, 0.5, colour, 0.5, 0)
    panel = np.hstack([img, colour, overlay])

    out = out_dir / f"{f.parent.name}.png"
    cv2.imwrite(str(out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    print("saved", out)