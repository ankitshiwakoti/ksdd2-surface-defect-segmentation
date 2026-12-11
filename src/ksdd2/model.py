from __future__ import annotations

import segmentation_models_pytorch as smp


def build_model(config: dict):
    if config.get("architecture", "unet").lower() != "unet":
        raise ValueError("This controlled study fixes the architecture to U-Net.")
    if config.get("encoder", "resnet18").lower() != "resnet18":
        raise ValueError("This controlled study fixes the encoder to ResNet18.")
    # Keep the architecture fixed to isolate the effects of
    # preprocessing and augmentation in each experiment.
    return smp.Unet(
        encoder_name="resnet18",
        encoder_weights=config.get("encoder_weights", "imagenet"),
        in_channels=int(config.get("in_channels", 3)),
        classes=1,
        # Return raw logits for numerically stable BCE computation.
        activation=None,
    )
