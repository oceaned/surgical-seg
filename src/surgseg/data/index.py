"""Find all frames of the CholecSeg8k dataset on disk."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Frame:
    video_id: str       # e.g. "video01"  -> the unit for the train/val/test split
    clip_id: str        # e.g. "video01_00080"
    frame_num: int      # e.g. 80
    image: Path
    watershed: Path


def list_frames(root):
    """ 
    Return every frame that has both its image and its watershed mask, sorted.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset not found at {root.resolve()}")

    frames = []
    missing = []
    for image in root.glob("*/*/*_endo.png"):
        watershed = image.with_name(image.name.replace("_endo.png", "_endo_watershed_mask.png"))
        if not watershed.exists():
            missing.append(image)
            continue
        frames.append(Frame(
            video_id=image.parent.parent.name,
            clip_id=image.parent.name,
            frame_num=int(image.name.split("_")[1]),
            image=image,
            watershed=watershed,
        ))

    if missing:
        print(f"WARNING: {len(missing)} images have no watershed mask, e.g. {missing[0]}")

    frames.sort(key=lambda f: (f.video_id, f.clip_id, f.frame_num))
    return frames