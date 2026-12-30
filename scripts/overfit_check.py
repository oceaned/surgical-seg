"""Overfit check: a correct training pipeline must be able to memorise 16 images."""

import time

import torch
from torch.utils.data import DataLoader

from surgseg.config import load_config
from surgseg.data.dataset import build_dataset
from surgseg.data.index import list_frames
from surgseg.data.split import load_split, split_frames
from surgseg.losses import build_loss
from surgseg.models import build_model
from surgseg.training import evaluate, set_seed, train_one_epoch
from surgseg.visualize import save_predictions

N_IMAGES = 16
EPOCHS = 100
SIZE = [256, 160]       # half size, to be fast on a CPU; both must be multiples of 32



def main():
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = load_config("configs/data.yaml")
    data_cfg["preprocess"]["size"] = SIZE
    train_cfg = load_config("configs/train.yaml")

    frames = list_frames(data_cfg["data"]["root"])
    train = split_frames(frames, load_split(data_cfg["data"]["split"]))["train"]
    few_frames = train[::len(train) // N_IMAGES][:N_IMAGES]
    dataset = build_dataset(data_cfg, few_frames, train=False)      # no augmentation
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = build_model(train_cfg["model"]).to(device)
    loss_fn = build_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, loader, loss_fn, optimizer, device)
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:>3}: train loss {loss:.3f}  ({time.perf_counter() - start:.0f} s)")

    # Measured on the SAME 16 images: this tests the code, not the quality of the model.
    _, cm = evaluate(model, loader, loss_fn, device, train_cfg["model"]["num_classes"])
    print("\nIoU on the 16 memorised images:")
    for class_id, value in enumerate(cm.iou().tolist()):
        print(f"  {class_id:>2} {dataset.names[class_id]:<24} {value:.3f}")

    save_predictions(model, dataset, range(0, N_IMAGES, 4), device, "outputs/overfit_check.png")
    print("saved outputs/overfit_check.png")

if __name__ == "__main__":
    main()