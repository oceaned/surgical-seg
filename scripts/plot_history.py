"""Draw the training curves of one run: loss, and val mIoU."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="folder that contains history.csv")
    run_dir = parser.parse_args().run_dir

    with open(run_dir / "history.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [float(r["train_loss"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]
    miou = [float(r["val_miou"]) for r in rows]
    best = miou.index(max(miou))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, train_loss, color=BLUE, linewidth=2, label="train")
    left.plot(epochs, val_loss, color=ORANGE, linewidth=2, label="val")
    left.set_title("Loss")
    left.legend(frameon=False)

    right.plot(epochs, miou, color=ORANGE, linewidth=2)
    right.plot(epochs[best], miou[best], "o", color=ORANGE, markersize=9)
    right.annotate(f"best: {miou[best]:.3f} (epoch {epochs[best]})", (epochs[best], miou[best]),
                   xytext=(0, 10), textcoords="offset points", ha="center")
    right.set_title("Val mIoU (8 classes)")
    right.set_ylim(0, 1)

    for ax in (left, right):
        ax.set_xlabel("epoch")
        ax.set_ylim(bottom=0)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(colors=GREY)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=150)
    print("saved", run_dir / "curves.png")


if __name__ == "__main__":
    main()