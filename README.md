# surgical-seg
Real-time semantic segmentation of laparoscopic surgery video (CholecSeg8k)


# Labels come from the watershed mask, because:
    - every pixel has a label (the annotation mask leaves about half the image at 0);
    - one number per pixel, so a simple lookup from code to class ID. The colour mask has the same information but needs 3-number colours and the BGR/RGB conversion, which is an easy place for bugs;
    - the only odd code is 255, the 1-pixel frame around the image, which we map to "ignore".
