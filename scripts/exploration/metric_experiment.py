import torch

from surgseg.metrics import ConfusionMatrix, mean_iou

# One "image" of 2 x 4 pixels, 3 classes. The last pixel is ignored.
labels = torch.tensor([[[0, 0, 0, 0],
                        [0, 0, 1, 255]]])

lazy = torch.tensor([[[0, 0, 0, 0],          # always answers "class 0"
                      [0, 0, 0, 0]]])
careful = torch.tensor([[[0, 0, 0, 0],       # finds class 1, with one mistake
                         [0, 1, 1, 2]]])

for name, predictions in [("lazy", lazy), ("careful", careful)]:
    cm = ConfusionMatrix(num_classes=3)
    cm.update(predictions, labels)
    accuracy = cm.matrix.diag().sum() / cm.matrix.sum()
    print(f"\n{name}\n{cm.matrix}")
    print(f"pixel accuracy: {accuracy.item():.3f}")
    print("IoU per class: ", [round(x, 3) for x in cm.iou().tolist()])
    print(f"mIoU (classes 0 and 1): {mean_iou(cm.iou(), [0, 1]):.3f}")