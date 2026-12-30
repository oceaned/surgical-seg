"""Pictures of the model's predictions."""

from pathlib import Path

import cv2
import numpy as np
import torch

from .data.masks import colorize, read_image


def save_predictions(model, dataset, indices, device, path):
    """Save one row per image: photo | true label | prediction."""
    model.eval()
    rows = []
    for i in indices:
        image, label = dataset[i]
        with torch.no_grad():
            logits = model(image.unsqueeze(0).to(device))
        prediction = logits.argmax(dim=1)[0].cpu().numpy()
        photo = cv2.resize(read_image(dataset.frames[i].image), dataset.size)
        rows.append(np.hstack([photo, colorize(label.numpy()), colorize(prediction)]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))