"""Train the segmentation model and keep the best version, judged on the val videos."""

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from surgseg.config import load_config
from surgseg.data.dataset import build_dataset
from surgseg.data.index import list_frames
from surgseg.data.split import load_split, split_frames
from surgseg.losses import build_loss
from surgseg.metrics import mean_iou
from surgseg.models import build_model
from surgseg.training import evaluate, set_seed, train_one_epoch


def spread(frames, n):
    """n frames spread over the whole list (all of them if n is None)."""
    if n is None or n >= len(frames):
        return frames
    return frames[::len(frames) // n][:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, help="replaces the value in train.yaml")
    parser.add_argument("--max-frames", type=int, help="use only N train and N val frames")
    parser.add_argument("--workers", type=int, help="replaces num_workers in train.yaml")
    parser.add_argument("--output-dir", help="replaces output_dir in train.yaml")
    parser.add_argument("--seed", type=int, help="replaces seed in train.yaml")
    args = parser.parse_args()

    data_cfg = load_config("configs/data.yaml")
    train_cfg = load_config("configs/train.yaml")
    settings = train_cfg["training"]
    if args.epochs is not None:
        settings["epochs"] = args.epochs
    if args.workers is not None:
        settings["num_workers"] = args.workers
    if args.output_dir is not None:
        settings["output_dir"] = args.output_dir
    if args.seed is not None:
        settings["seed"] = args.seed
    epochs = settings["epochs"]
    set_seed(settings["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    split = load_split(data_cfg["data"]["split"])
    sets = split_frames(list_frames(data_cfg["data"]["root"]), split)
    train_ds = build_dataset(data_cfg, spread(sets["train"], args.max_frames), train=True)
    val_ds = build_dataset(data_cfg, spread(sets["val"], args.max_frames), train=False)
    batch_size, workers = settings["batch_size"], settings["num_workers"]
    train_loader = DataLoader(train_ds, batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False, num_workers=workers)
    print(f"{len(train_ds)} train images, {len(val_ds)} val images, "
          f"device: {device}, seed: {settings['seed']}")

    # Model
    num_classes = train_cfg["model"]["num_classes"]
    model = build_model(train_cfg["model"]).to(device)
    loss_fn = build_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])

    # Training
    out_dir = Path(settings["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    best_miou = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, cm = evaluate(model, val_loader, loss_fn, device, num_classes)
        miou = mean_iou(cm.iou(), split["evaluable_classes"])
        history.append([epoch, train_loss, val_loss, miou])

        note = ""
        if miou > best_miou:
            best_miou = miou
            torch.save({"model": model.state_dict(), "config": train_cfg,
                        "epoch": epoch, "val_miou": miou}, out_dir / "best.pt")
            note = "  <- best, saved"
        print(f"epoch {epoch:>3}: train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
              f"val mIoU {miou:.3f}  ({time.perf_counter() - start:.0f} s){note}")

        with open(out_dir / "history.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_miou"])
            writer.writerows(history)


if __name__ == "__main__":
    main()