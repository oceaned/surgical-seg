from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from surgseg.data.dataset import CholecSegDataset
from surgseg.data.index import list_frames

MAPPING = Path(__file__).parents[1] / "configs" / "class_mapping.yaml"
H, W = 48, 86      # small, same aspect ratio as 480 x 854


def write_frame(clip_dir, frame_num, with_mask=True):
    """Write a fake image and (optionally) its watershed mask, with real file names."""
    rng = np.random.default_rng(frame_num)
    image = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)

    codes = np.full((H, W), 50, dtype=np.uint8)   # background
    codes[:, W // 2:] = 21                        # liver
    codes[10:30, 10:30] = 22                      # gallbladder
    codes[0, :] = 255                             # a border line, like the real masks

    cv2.imwrite(str(clip_dir / f"frame_{frame_num}_endo.png"), image)
    if with_mask:
        mask = cv2.merge([codes, codes, codes])  # 3 identical channels, like the real masks
        cv2.imwrite(str(clip_dir / f"frame_{frame_num}_endo_watershed_mask.png"), mask)


@pytest.fixture
def fake_root(tmp_path):
    """2 videos x 1 clip x 2 frames, plus one image whose mask is missing."""
    for video, start in [("video01", 80), ("video12", 15750)]:
        clip = tmp_path / video / f"{video}_{start:05d}"
        clip.mkdir(parents=True)
        write_frame(clip, start)
        write_frame(clip, start + 20)
    write_frame(tmp_path / "video12" / "video12_15750", 15799, with_mask=False)
    return tmp_path


def test_list_frames_finds_complete_frames_in_time_order(fake_root, capsys):
    frames = list_frames(fake_root)
    assert len(frames) == 4                                   # the incomplete one is skipped
    assert [f.frame_num for f in frames] == [80, 100, 15750, 15770]
    assert [f.video_id for f in frames] == ["video01", "video01", "video12", "video12"]
    assert "1 images have no watershed mask" in capsys.readouterr().out


@pytest.mark.parametrize("train", [False, True])
def test_dataset_sample_types_and_shapes(fake_root, train):
    ds = CholecSegDataset(list_frames(fake_root), MAPPING, size=(64, 36), train=train)
    image, label = ds[0]
    assert image.shape == (3, 36, 64) and image.dtype == torch.float32
    assert label.shape == (36, 64) and label.dtype == torch.int64
    assert set(torch.unique(label).tolist()) <= {0, 2, 10, 255}


def test_dataloader_makes_batches(fake_root):
    ds = CholecSegDataset(list_frames(fake_root), MAPPING, size=(64, 36), train=True)
    images, labels = next(iter(DataLoader(ds, batch_size=4)))
    assert images.shape == (4, 3, 36, 64)
    assert labels.shape == (4, 36, 64)