# Real-time surgical scene segmentation (CholecSeg8k)

Pixel-level segmentation of laparoscopic cholecystectomy video into 13 classes
(organs, tissues, instruments), designed for real-time inference.



## Dataset

[CholecSeg8k](https://www.kaggle.com/datasets/newslab/cholecseg8k): 8,080 frames
(854 x 480) from 17 videos of the Cholec80 dataset, grouped in 101 clips of 80
consecutive frames, annotated at pixel level for 13 classes.
The data is **not** included in this repo (licence: CC BY-NC-SA 4.0).

## Train/val/test split (by video)

Frames from the same video are nearly identical, so the split is by **video**, never by
frame. The split is fixed in [`configs/split.yaml`](configs/split.yaml) and was chosen by
[`scripts/search_split.py`](scripts/search_split.py), which checks all 20,020 ways to pick
2 val and 3 test videos and applies these rules:

1. **video01, video09 and video12 stay in train.** They are the only real source of blood,
   cystic duct, hepatic vein, liver ligament and connective tissue, so the model can learn
   all 13 classes.
2. **Val and test each contain at least 20 frames of L-hook and of GI tract**, so both
   instruments and the GI tract can be measured.
3. **Frame proportions as close as possible to 70 / 15 / 15.**
4. **Ties broken by the weakest evaluable class in test** (the class with the fewest frames):
   many splits reach the same proportions because videos are made of 80-frame clips.

| Set | Videos | Frames |
| --- | --- | --- |
| Train | video01, 09, 12, 17, 18, 25, 26, 27, 28, 35, 37, 43 | 5,680 (70.3%) |
| Val | video24, video55 | 1,200 (14.9%) |
| Test | video20, video48, video52 | 1,200 (14.9%) |

The test set was chosen from label counts only, before any model was trained.

**Evaluable on test (8 classes):** background, abdominal wall, liver, GI tract, fat,
grasper, L-hook, gallbladder. The weakest is GI tract (342 test frames).

**Not evaluable on test (5 classes):** connective tissue, blood, cystic duct, hepatic vein,
liver ligament. Each is annotated in only one or two videos (see "What I found"),
all kept in train. Results for these classes will not be reported.

**Notes**
- video52 (test) keeps the region outlines coded 255; those pixels are ignored, so its
  object boundaries are slightly less covered in evaluation.
- With only 3 test videos, scores depend partly on which videos are in test.
  Cross-validation by video would reduce this and is a possible extension.
- Planned extra experiment: train with video12 held out, to see which classes the model
  confuses with hepatic vein, a class it has never seen.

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

## Baseline results (validation)

U-Net with an ImageNet-pretrained ResNet18 encoder, 512 x 288 input, cross-entropy without
class weights, AdamW, 20 epochs on one Tesla T4 (about 1 h 30). The checkpoint with the best
val mIoU is kept (epoch 15).

| Class | IoU | Pixels found | Most often mistaken for |
| --- | --- | --- | --- |
| Black background | 0.985 | 99.4% | Abdominal wall (0.2%) |
| Liver | 0.843 | 92.3% | Fat (2.6%) |
| Abdominal wall | 0.812 | 84.4% | Fat (7.4%) |
| Fat | 0.729 | 93.8% | Liver (2.2%) |
| Gallbladder | 0.675 | 79.6% | Abdominal wall (6.2%) |
| L-hook | 0.616 | 94.8% | Grasper (3.3%) |
| Grasper | 0.600 | 87.6% | L-hook (4.4%) |
| GI tract | 0.573 | 59.7% | Gallbladder (18.7%) |
| **mIoU (8 classes)** | **0.729** | | |

See the [training curves](docs/images/baseline_curves.png).

- Val mIoU is already 0.694 after one epoch and then varies between 0.63 and 0.73: neighbouring
  frames are nearly identical, so more epochs add little.
- Train loss (0.05) is far below val loss (0.40-0.66): the model overfits to the 12 training videos.
- Instruments are mostly found, but many other pixels are also labelled as instruments, which
  lowers their IoU.
- **Limits:** one seed, 2 val videos (the L-hook is in only one of them), and the checkpoint was
  chosen on these same videos, so these scores are optimistic. The test videos are still unused.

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
python scripts/search_split.py      # search and rank all splits by video
python scripts/train.py             # train; add --epochs 2 --max-frames 16 for a quick check
python scripts/overfit_check.py     # check: memorise 16 images (a few minutes on CPU)
python scripts/plot_history.py outputs/runs/baseline   # training curves
python scripts/analyse_val.py outputs/runs/baseline    # IoU per class and pictures, on val
pytest                              # 37 tests, no dataset needed
```

Settings (data path, image size, augmentation) are in `configs/data.yaml`;
the mask-code -> class mapping is in `configs/class_mapping.yaml`.

## Project structure

```
configs/              settings, class mapping, split
  data.yaml           data path, image size, augmentation
  class_mapping.yaml  mask code -> class ID
  split.yaml          train/val/test videos
  train.yaml          model and training settings
src/surgseg/          library code
  config.py           load the config
  models.py           U-Net with a pretrained encoder
  losses.py           cross-entropy that skips ignored pixels
  metrics.py          confusion matrix, IoU per class, mIoU
  training.py         training and evaluation loops
  visualize.py        pictures: photo | true label | prediction
  data/index.py       find all frames (video, clip, frame number, paths)
  data/masks.py       read images and masks, codes -> class IDs, colouring
  data/transforms.py  resize, augment, normalise (OpenCV)
  data/dataset.py     PyTorch Dataset
  data/stats.py       class statistics
  data/split.py       load the split, divide frames by video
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
2. ~~Train/val/test split by video~~
3. ~~Fine-tune a pretrained segmentation model~~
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