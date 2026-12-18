import math

import torch

from surgseg.losses import build_loss

loss_fn = build_loss()

# One "image" of 1 x 2 pixels, 3 classes. True labels: class 0, then class 2.
labels = torch.tensor([[[0, 2]]])                       # shape (1, 1, 2)

right = torch.tensor([[[[5.0, 0.0]], [[0.0, 0.0]], [[0.0, 5.0]]]])   # high score on the true class
wrong = torch.tensor([[[[0.0, 5.0]], [[5.0, 5.0]], [[0.0, 0.0]]]])   # high score elsewhere
unsure = torch.zeros(1, 3, 1, 2)                         # all scores equal

print("confident and right:", round(loss_fn(right, labels).item(), 3))
print("confident and wrong:", round(loss_fn(wrong, labels).item(), 3))
print("unsure (all equal): ", round(loss_fn(unsure, labels).item(), 3),
      " vs ln(3) =", round(math.log(3), 3))

# Ignore: label the second pixel 255. Only the first pixel counts,
# so changing the second pixel's scores must not change the loss.
labels_ignore = torch.tensor([[[0, 255]]])
mixed = right.clone()
mixed[..., 1] = wrong[..., 1]          # replace pixel 2's scores with "wrong" ones
print("with pixel 2 ignored:", round(loss_fn(right, labels_ignore).item(), 3),
      "=", round(loss_fn(mixed, labels_ignore).item(), 3))