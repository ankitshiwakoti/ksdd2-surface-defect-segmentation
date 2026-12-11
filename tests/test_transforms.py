import numpy as np
import torch

from ksdd2.transforms import build_transform


def make_config():
    return {
        "height": 64,
        "width": 32,
        "standard_augmentation": True,
        "augmentation_params": {
            "horizontal_flip_p": 1.0,
            "vertical_flip_p": 0.0,
            "affine_p": 0.0,
            "brightness_contrast_p": 0.0,
        },
    }


def make_sample():
    image = np.zeros((64, 32, 3), dtype=np.uint8)
    mask = np.zeros((64, 32), dtype=np.uint8)

    image[20:30, 3:8] = 255
    mask[20:30, 3:8] = 1

    return image, mask


def test_training_augmentation_enabled():
    transform = build_transform(make_config(), training=True)
    names = [type(t).__name__ for t in transform.transforms]

    assert "HorizontalFlip" in names
    assert "VerticalFlip" in names
    assert "ShiftScaleRotate" in names
    assert "RandomBrightnessContrast" in names


def test_validation_augmentation_disabled():
    transform = build_transform(make_config(), training=False)
    names = [type(t).__name__ for t in transform.transforms]

    assert names == ["Resize", "Normalize", "ToTensorV2"]


def test_image_mask_alignment():
    image, mask = make_sample()

    transform = build_transform(make_config(), training=True)
    result = transform(image=image, mask=mask)

    expected_mask = torch.from_numpy(
        np.fliplr(mask).copy()
    )

    assert torch.equal(result["mask"], expected_mask)

    image_region = result["image"][0] > 0
    assert torch.equal(image_region, expected_mask.bool())


def test_mask_remains_binary():
    config = make_config()
    config["augmentation_params"]["affine_p"] = 1.0
    config["height"] = 80
    config["width"] = 40

    transform = build_transform(config, training=True)
    image, mask = make_sample()

    for _ in range(20):
        result = transform(image=image, mask=mask)
        values = set(torch.unique(result["mask"]).tolist())

        assert values.issubset({0, 1})
        assert result["mask"].shape == (80, 40)


def test_backward_compatibility():
    config = make_config()
    del config["augmentation_params"]

    transform = build_transform(config, training=True)
    image, mask = make_sample()

    result = transform(image=image, mask=mask)

    assert result["image"].shape == (3, 64, 32)
    assert result["mask"].shape == (64, 32)
