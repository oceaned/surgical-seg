"""PyTorch Dataset for CholecSeg8k: (image tensor 3xHxW float, label tensor HxW long)."""

import numpy as np
import torch
from torch.utils.data import Dataset

from .masks import build_lut, load_mapping, mask_to_label, read_image, read_watershed
from .transforms import augment, normalize, resize_pair


class CholecSegDataset(Dataset):
    def __init__(self, frames, mapping_path, size=(512, 288), train=False, augment_settings=None):
        """
        frames            list of Frame (from list_frames), already filtered by the caller,
                          e.g. only the training videos
        mapping_path      path to configs/class_mapping.yaml
        size              output (width, height)
        train             True -> apply random augmentation
        augment_settings  dict of keyword arguments for augment(), e.g. {"contrast": 0.2}
        """
        self.frames = list(frames)
        code_to_id, self.names, self.ignore_index, self.known_ignore = load_mapping(mapping_path)
        self.lut = build_lut(code_to_id, self.ignore_index)
        self.size = size
        self.train = train
        self.augment_settings = augment_settings or {}

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        f = self.frames[i]
        image = read_image(f.image)
        label = mask_to_label(read_watershed(f.watershed), self.lut,
                              self.ignore_index, self.known_ignore)
        image, label = resize_pair(image, label, self.size)
        if self.train:
            image, label = augment(image, label, self.ignore_index, **self.augment_settings)
        image = normalize(image)

        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        label = torch.from_numpy(label.astype(np.int64))
        return image, label

    def video_ids(self):
        """The video of every sample, in order (used to check the split by video)."""
        return [f.video_id for f in self.frames]


def build_dataset(cfg, frames, train):
    """A CholecSegDataset configured from the config dictionary."""
    return CholecSegDataset(
        frames,
        mapping_path=cfg["data"]["mapping"],
        size=tuple(cfg["preprocess"]["size"]),
        train=train,
        augment_settings=cfg["augment"],
    )   