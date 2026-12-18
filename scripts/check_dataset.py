import torch
from torch.utils.data import DataLoader

from surgseg.data.dataset import CholecSegDataset, build_dataset
from surgseg.data.index import list_frames
from surgseg.config import load_config
from surgseg.data.split import load_split, split_frames

def main():
    cfg = load_config()
    frames = list_frames(cfg["data"]["root"])
    sets = split_frames(frames, load_split(cfg["data"]["split"]))

    for name in ("train", "val", "test"):
        videos = sorted({f.video_id for f in sets[name]})
        print(f"{name:<5} {len(sets[name]):>5} frames  {', '.join(videos)}")

    train_ds = build_dataset(cfg, sets["train"], train=True)
    val_ds = build_dataset(cfg, sets["val"], train=False)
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