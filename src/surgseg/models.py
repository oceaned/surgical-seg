"""Segmentation models."""

import segmentation_models_pytorch as smp


def build_model(model_cfg):
    """A U-Net with a pretrained encoder, from the `model:` section of train.yaml."""
    if model_cfg["architecture"] != "unet":
        raise ValueError(f"Unknown architecture: {model_cfg['architecture']}")
    return smp.Unet(
        encoder_name=model_cfg["encoder"],
        encoder_weights=model_cfg["encoder_weights"],
        classes=model_cfg["num_classes"],
    )