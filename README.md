# Real-time surgical scene segmentation (CholecSeg8k)

Pixel-level segmentation of laparoscopic cholecystectomy video into 13 classes
(organs, tissues, instruments), designed for real-time inference.



## Dataset

[CholecSeg8k](https://www.kaggle.com/datasets/newslab/cholecseg8k): 8,080 frames
(854 x 480) from 17 videos of the Cholec80 dataset, grouped in 101 clips of 80
consecutive frames, annotated at pixel level for 13 classes.
The data is **not** included in this repo (licence: CC BY-NC-SA 4.0).

### What I found when checking the data

- **Labels:** each frame has 3 masks. I use the *watershed* mask: one value per pixel,
  every pixel labelled (the hand-drawn annotation mask leaves ~50% of pixels unlabelled).
- **Documentation error:** the class table lists codes as hex (`#505050`), but the
  values in the masks are decimal (50). Verified against all codes found in the data.
- **Non-class values**, mapped to an *ignore* label (255):
  - 255: a 1-pixel frame around every image (2,664 px = 854x480 - 852x478); in
    video43 and video52 also the outlines between all regions;
  - 0: 3 pixels in a single frame (annotation glitch).
- **Class imbalance:** background, abdominal wall, liver and fat cover 85% of pixels;
  hepatic vein (0.010%) and cystic duct (0.037%) are very rare.
- **Classes annotated in very few videos:** hepatic vein (video12 only), blood
  (video01 only), liver ligament (video09 only), connective tissue (video01, video12),
  cystic duct (video01, video12, video17). With a split by video, these classes
  cannot be both trained and tested; this shapes the evaluation design.
- **Class names** were checked visually: instruments, background, liver and blood
  match clearly; tissue classes could not be verified without clinical expertise.

Details: [`docs/dataset_description.md`](docs/dataset_description.md).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
pip install -e ".[dev]"
```

Download the dataset and extract it to `data/raw/cholecseg8k/`
(or set the `CHOLECSEG_ROOT` environment variable to its location).

## Usage

```bash
python scripts/dataset_summary.py   # frames per video
python scripts/check_labels.py      # visual check: frame | labels | overlay
python scripts/check_augment.py     # visual check of augmentations
python scripts/check_dataset.py     # Dataset / DataLoader shapes, split check
python scripts/class_stats.py       # class statistics -> outputs/class_stats.csv
pytest                              # 19 tests, no dataset needed
```

Settings (data path, image size, augmentation) are in `configs/data.yaml`;
the mask-code -> class mapping is in `configs/class_mapping.yaml`.

## Project structure

```
configs/              settings and class mapping
src/surgseg/          library code
  config.py           load the config
  data/index.py       find all frames (video, clip, frame number, paths)
  data/masks.py       read images and masks, codes -> class IDs, colouring
  data/transforms.py  resize, augment, normalise (OpenCV)
  data/dataset.py     PyTorch Dataset
  data/stats.py       class statistics
scripts/              runnable tools; scripts/exploration/ = how the decisions were made
tests/                pytest tests on synthetic data
docs/                 dataset notes
```

## Design choices

- **OpenCV for all image processing**; images resized with linear interpolation,
  labels **always** with nearest-neighbour (linear interpolation invents class IDs
  at boundaries, demonstrated in `scripts/exploration/resize_experiment.py`).
- **Augmentation by hand with OpenCV** (flip, rotation, brightness/contrast, blur):
  geometric transforms applied identically to image and label, photometric to the
  image only. Albumentations would offer more transforms; four simple ones did not
  justify the dependency.
- **ImageNet normalisation**, since the model will be ImageNet-pretrained.
- **Split by video, never by frame**: neighbouring frames are nearly identical.

## Roadmap

1. ~~Data pipeline~~
2. Train/val/test split by video
3. Fine-tune a pretrained segmentation model
4. Evaluation: per-class IoU, 2-3 random seeds
5. Optical flow between consecutive frames (OpenCV)
6. ONNX export, inference with `cv2.dnn`, latency / FPS
7. Dockerfile and CI (GitHub Actions)
8. Results and limitations

## Licence and citation

Code: MIT. Dataset: CC BY-NC-SA 4.0 (non-commercial), not redistributed here.

If you use the dataset, cite:

> W.-Y. Hong, C.-L. Kao, Y.-H. Kuo, J.-R. Wang, W.-L. Chang, C.-S. Shih.
> *CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy
> Based on Cholec80.* arXiv:2012.12453, 2020.

CholecSeg8k is derived from Cholec80 (Twinanda et al., *EndoNet*, IEEE TMI 2017).