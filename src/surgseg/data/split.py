"""Train/val/test split by video."""

from pathlib import Path

import yaml

SETS = ("train", "val", "test")


def load_split(path: str | Path):
    """Read the split file; refuse a video listed in two sets."""
    with open(path) as f:
        split = yaml.safe_load(f)
    seen = {}                                  # video -> set it was first found in
    for name in SETS:
        for video in split[name]:
            if video in seen:
                raise ValueError(f"{video} is in both '{seen[video]}' and '{name}'")
            seen[video] = name
    return split


def split_frames(frames, split):
    """Divide frames into {"train": [...], "val": [...], "test": [...]} by video.

    Every frame's video must appear in the split: a forgotten video would otherwise
    silently disappear from all three sets.
    """
    known = set().union(*(split[name] for name in SETS))
    unknown = {f.video_id for f in frames} - known
    if unknown:
        raise ValueError(f"Videos missing from the split: {sorted(unknown)}")
    return {name: [f for f in frames if f.video_id in set(split[name])] for name in SETS}