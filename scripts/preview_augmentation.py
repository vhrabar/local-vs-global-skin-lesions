from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from lvg.config import load_config
from lvg.data.augmentations import HAM10000_MEAN, HAM10000_STD, IMAGENET_MEAN, IMAGENET_STD
from lvg.data.dataset import build_dataloaders
from lvg.data.split import CLASSES


def denormalize(image, pretrained: bool):
    """
    Reverse normalization for visualization.

    :param image: normalized image tensor
    :param pretrained: pretrained or clean setup
    :return: RGB tensor with values in [0, 1]
    """
    if pretrained:
        mean = IMAGENET_MEAN
        std = IMAGENET_STD
    else:
        mean = HAM10000_MEAN
        std = HAM10000_STD

    mean = image.new_tensor(mean).view(3, 1, 1)
    std = image.new_tensor(std).view(3, 1, 1)

    return (image * std + mean).clamp(0, 1)


def main():
    config = load_config(Path("configs/base.toml"), overrides=["data.num_workers=0"])

    loaders = build_dataloaders(config)
    dataset = loaders["train"].dataset

    num_augmentations = 4

    fig, axes = plt.subplots(len(CLASSES), num_augmentations + 1, figsize=(15, 20))  # noqa: RUF059

    for row, class_name in enumerate(CLASSES):
        index = np.random.choice(np.where(np.array(dataset.labels) == row)[0])  # noqa: NPY002

        image_id = dataset.image_ids[index]
        path = dataset.image_paths[image_id]

        original = np.array(Image.open(path).convert("RGB"))

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(f"{class_name} - Original")
        axes[row, 0].axis("off")

        for col in range(1, num_augmentations + 1):
            image, label = dataset[index]  # noqa: RUF059
            image = denormalize(image[:3], config.model.pretrained)

            axes[row, col].imshow(image.permute(1, 2, 0))
            axes[row, col].set_title(f"Augmentation {col}")
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
