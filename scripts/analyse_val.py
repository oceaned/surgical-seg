"""Look at one trained model on the val videos: IoU per class, main confusion, pictures."""

import argparse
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
from surgseg.training import evaluate
from surgseg.visualize import save_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="folder that contains best.pt")
    run_dir = parser.parse_args().run_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Rebuild the model, then put the trained weights in it
    checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    model_cfg = checkpoint["config"]["model"]
    model = build_model({**model_cfg, "encoder_weights": None}).to(device)
    model.load_state_dict(checkpoint["model"])
    print(f"model of epoch {checkpoint['epoch']}, val mIoU when saved: {checkpoint['val_miou']:.3f}")

    # Val videos only: the test videos stay unused until the final evaluation
    data_cfg = load_config("configs/data.yaml")
    split = load_split(data_cfg["data"]["split"])
    frames = split_frames(list_frames(data_cfg["data"]["root"]), split)["val"]
    dataset = build_dataset(data_cfg, frames, train=False)
    loader = DataLoader(dataset, batch_size=8)
    print(f"evaluating {len(dataset)} val images on {device}, please wait...")
    _, cm = evaluate(model, loader, build_loss(), device, model_cfg["num_classes"])

    iou = cm.iou()
    print(f"\n{'class':<24} {'IoU':>6} {'found':>7}   most often mistaken for")
    for c in split["evaluable_classes"]:
        row = cm.matrix[c].float() / cm.matrix[c].sum()     # where the pixels of class c went
        found = row[c].item()
        row[c] = 0                                          # keep only the mistakes
        wrong = int(row.argmax())
        print(f"{dataset.names[c]:<24} {iou[c].item():>6.3f} {found:>7.1%}   "
              f"{dataset.names[wrong]} ({row[wrong].item():.1%})")
    print(f"{'mIoU':<24} {mean_iou(iou, split['evaluable_classes']):>6.3f}")

    # 6 images spread over the val videos, the last ones from video55
    step = len(dataset) // 6
    save_predictions(model, dataset, range(step // 2, len(dataset), step), device,
                     run_dir / "val_examples.png")
    print("\nsaved", run_dir / "val_examples.png")


if __name__ == "__main__":
    main()