import time

import torch
from torch.utils.data import DataLoader

from surgseg.config import load_config
from surgseg.data.dataset import build_dataset
from surgseg.data.index import list_frames
from surgseg.data.split import load_split, split_frames
from surgseg.models import build_model


def main():
    data_cfg = load_config("configs/data.yaml")
    train_cfg = load_config("configs/train.yaml")

    frames = list_frames(data_cfg["data"]["root"])
    sets = split_frames(frames, load_split(data_cfg["data"]["split"]))
    val_ds = build_dataset(data_cfg, sets["val"], train=False)
    images, labels = next(iter(DataLoader(val_ds, batch_size=2)))

    model = build_model(train_cfg["model"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: U-Net + {train_cfg['model']['encoder']}, {n_params / 1e6:.1f} million parameters")

    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        logits = model(images)
        seconds = time.perf_counter() - start

    print("input :", tuple(images.shape))
    print("output:", tuple(logits.shape))
    predictions = logits.argmax(dim=1)
    print("predicted class IDs:", torch.unique(predictions).tolist())
    print(f"CPU time for 2 images: {seconds:.2f} s  (~{2 / seconds:.1f} images per second)")


if __name__ == "__main__":
    main()