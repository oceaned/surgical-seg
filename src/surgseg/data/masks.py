"""Watershed masks -> class IDs, and colouring of label images."""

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


def read_watershed(path):
    """
    Read a watershed mask as an H x W uint8 array of codes.
    """
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if m.ndim == 3:
        m = m[:, :, 0]          # the 3 channels are identical
    return m


def mask_to_label(mask, lut, ignore_index, known_ignore_codes):
    """
    Convert a watershed mask to a label image.
    Watershed mask (H x W or H x W x 3) -> H x W array of class IDs.
    """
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
    lut = np.full((256, 3), 255, dtype=np.uint8)
    lut[: len(palette)] = palette
    return lut[label]


def read_image(path):
    """Read an image as an H x W x 3 RGB uint8 array."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)