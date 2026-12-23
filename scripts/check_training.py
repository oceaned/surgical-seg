"""Check that the training loop works: the loss must go down on 4 images."""

import time

import torch
from torch.utils.data import DataLoader

from surgseg.config import load_config
from surgseg.data.dataset import build_dataset
from surgseg.data.index import list_frames
from surgseg.data.split import load_split, split_frames
from surgseg.losses import build_loss
from surgseg.models import build_model
from surgseg.training import train_one_epoch


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = load_config("configs/data.yaml")
    train_cfg = load_config("configs/train.yaml")

    frames = list_frames(data_cfg["data"]["root"])
    sets = split_frames(frames, load_split(data_cfg["data"]["split"]))
    few_frames = sets["train"][::1420]              # 4 images from 4 different videos
    dataset = build_dataset(data_cfg, few_frames, train=False)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    print(f"{len(dataset)} images, {len(loader)} batches per epoch, device: {device}")

    model = build_model(train_cfg["model"]).to(device)
    loss_fn = build_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    for epoch in range(5):
        start = time.perf_counter()
        loss = train_one_epoch(model, loader, loss_fn, optimizer, device)
        print(f"epoch {epoch}: loss = {loss:.3f}  ({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()