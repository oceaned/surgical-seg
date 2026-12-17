import torch
from torch.utils.data import DataLoader

from surgseg.data.dataset import CholecSegDataset
from surgseg.data.index import list_frames


def main():
    frames = list_frames("data/raw/cholecseg8k")

    # A preview of step 2: split BY VIDEO (just an example split for now)
    train_frames = [f for f in frames if f.video_id != "video01"]
    val_frames = [f for f in frames if f.video_id == "video01"]

    train_ds = CholecSegDataset(train_frames, "configs/class_mapping.yaml", train=True)
    val_ds = CholecSegDataset(val_frames, "configs/class_mapping.yaml", train=False)
    print("train samples:", len(train_ds), "  val samples:", len(val_ds))

    shared = set(train_ds.video_ids()) & set(val_ds.video_ids())
    print("videos in both sets:", shared)          # must be an empty set

    image, label = train_ds[0]
    print("one sample -> image", tuple(image.shape), image.dtype,
          "  label", tuple(label.shape), label.dtype)
    print("label IDs:", torch.unique(label).tolist())

    loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    images, labels = next(iter(loader))
    print("one batch -> images", tuple(images.shape), "  labels", tuple(labels.shape))


if __name__ == "__main__":
    main()