# CholecSeg8k: dataset description

Source: https://www.kaggle.com/datasets/newslab/cholecseg8k
(copied on 2026-12-14)

## Our notes after checking the data

- The "RGB hexcode" column in the table below is wrong: the values are decimal, not hex.  For example `#505050` means the grey value 50, not 80 (0x50 = 80). Our survey of the masks found exactly the decimal codes.
- Watershed masks also contain code **255**: a 1-pixel frame around the image, and in video43 and video52 the outlines between all regions. Not a class: mapped to "ignore".
- One frame (video01, frame 400) contains 3 pixels of code **0** on a boundary. Annotation glitch: mapped to "ignore".
- Class codes were checked visually: instruments, background, liver and blood match clearly. Tissue classes could not be verified without clinical expertise; code 5 (liver ligament) is rare.
- Class statistics over all 8,080 frames: see `outputs/class_stats.csv` (from
  `scripts/class_stats.py`). Background, abdominal wall, liver and fat = 85% of pixels.
- Several classes are annotated in very few videos: hepatic vein (video12 only),
  blood (video01 only), liver ligament (video09 only), connective tissue (video01,
  video12), cystic duct (video01, video12, video17). Connective tissue and blood are
  surely present in other videos, so this reflects annotation choices per video.
  Consequence: with a split by video, these classes cannot be both trained and tested.

## Original description

About Dataset : Endoscope Semantic Segmentation

# Introduction
Computer-assisted surgery has been developed to enhance surgery correctness and safety. However, the researchers and engineers suffer from limited annotated data to develop and train better algorithms. Consequently, the development of fundamental algorithms such as Simultaneous Localization and Mapping (SLAM) are limited. This article elaborates the efforts of preparing the dataset for semantic segmentation, which is the foundation of many computer-assisted surgery mechanisms. Based on the Cholec80 dataset [1], we extracted 8,080 laparoscopic cholecystectomy image frames from 17 video clips in Cholec80, annotated the images, and released them to the public. The dataset is named CholecSeg8K. Each of these images are annotated at pixel-level for thirteen classes, which are commonly founded in laparoscopic cholecystectomy surgery. CholecSeg8k is released under the license CC BY-NC-SA 4.0.

# Data Collection
CholecSeg8K dataset uses the endoscopic images from Cholec80 [1], which is provided by Research Group CAMMA (Computational Analysis and Modeling of Medical Activities), as the base. The research group cooperated with the University Hospital of Strasbourg, IHU Strasbourg, and IRCAD to construct the dataset. Cholec80 contains 80 videos of cholecystectomy surgeries performed by 13 surgeons. Each video in Cholec80 captured the procedure at 25 fps and annotated tools presence and operation phases. Our work selected a subset of the videos provided by Cholec80 and created semantic segmentation masks at extracted frames in the selected videos.

# Data Details
Data in CholecSeg8K Dataset are grouped into a directory tree for better organization and accessibility. Each directory on the first level tree represents the video clips extract from Cholec80 and is named by the filename of the video clips. Each directory on the secondary level tree store the raw image data, annotation, and color masks for an 80 frame video clip. The directory is named according to the filename of original video clips and the index of the starting frame of the extracted video clip.

The frames are extracted and placed into directories, each containing 80 consecutive frames of the video with a resolution of 854x480 and the annotated semantic segmentation masks. There are a total of 101 directories and the total number of frames is 8080. The total number of classes of different objects is 13, including black background, abdominal wall, liver, gastrointestinal tract, fat, grasper, connective tissue, blood, cystic duct, L hook electrocautery (Instrument), gallbladder, hepatic vein, and liver ligament. In this dataset, not all 13 would appear in the same frame at the same time.

In the dataset, each frame comes with three masks, one color mask, one mask used by the annotation tool, and one watershed mask. The color mask is mainly used for visualization. The watershed mask contains objects with simpler pixel readings, i.e., the same value for three channels, for easier processing. The values are the IDs of the class in the annotation tool. The annotation tool used the other mask, which is the hand-drawn one during annotation, to generate the color mask and the watershed mask. The label is both presented in color masks and watershed masks. The watershed masks store the ID of the classes as pixel values for all three channels. The color mask paints the classes in different colors. The IDs and the colors are defined in the annotation tool.

Examples of Labeled Data
Table I shows the corresponding class names of the class numbers in Figure 1, 2, 3 and the RGB hex code in the watershed masks

Class Number	Class Name	RGB hexcode
Class 0	Black Background	#505050
Class 1	Abdominal Wall	#111111
Class 2	Liver	#212121
Class 3	Gastrointestinal Tract	#131313
Class 4	Fat	#121212
Class 5	Grasper	#313131
Class 6	Connective Tissue	#232323
Class 7	Blood	#242424
Class 8	Cystic Duct	#252525
Class 9	L-hook Electrocautery	#323232
Class 10	Gallbladder	#222222
Class 11	Hepatic Vein	#333333
Class 12	Liver Ligament	#050505