from pathlib import Path

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from lvg.config import load_config
from lvg.data.augmentations import get_resize_transforms
from lvg.data.dataset import build_dataloaders
from lvg.data.split import CLASSES


def main():
    config = load_config(Path("configs/base.toml"), overrides=["data.num_workers=0"])

    loaders = build_dataloaders(config)
    dataset = loaders["train"].dataset
    size = config.data.image_size

    methods = ["squash", "center_crop", "resize_and_pad"]

    fig, axes = plt.subplots(len(CLASSES), len(methods) + 1, figsize=(12, 20))  # noqa: RUF059

    for row, class_name in enumerate(CLASSES):
        index = np.random.choice(np.where(np.array(dataset.labels) == row)[0])  # noqa: NPY002

        image_id = dataset.image_ids[index]
        path = dataset.image_paths[image_id]

        original = np.array(Image.open(path).convert("RGB"))

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(f"{class_name} - Original")
        axes[row, 0].axis("off")

        for col, method in enumerate(methods, start=1):
            transform = A.Compose([*get_resize_transforms(size, method)])
            image = transform(image=original)["image"]

            axes[row, col].imshow(image)
            axes[row, col].set_title(f"Augmentation {col}")
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
