import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

from lvg.config import ExperimentConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PRETRAINED_STATS = {"vit": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}

HAM10000_MEAN = (0.764, 0.546, 0.571)
HAM10000_STD = (0.141, 0.152, 0.170)


class SyntheticVignette(A.ImageOnlyTransform):
    """
    Add dark corners.
    """

    def apply(self, img, **params):
        strength = self.py_random.uniform(0.5, 0.9)
        height, width = img.shape[:2]

        center_x = width / 2
        center_y = height / 2
        max_distance = center_x**2 + center_y**2

        x, y = np.meshgrid(np.arange(width), np.arange(height))

        distance = (x - center_x) ** 2 + (y - center_y) ** 2
        factor = 1 - strength * distance / max_distance

        factor = factor.reshape(height, width, 1)
        result = img * factor

        return result.astype(img.dtype)


def get_normalization(pretrained: bool, model_name: str) -> A.Normalize:
    """
     Normalizes images with values calculated in data analysis or with pretrained weights recipes.

    :param pretrained: pretrained or clean setup
    :param model_name: registered model name
    :return: normalized values
    """
    if pretrained:
        mean, std = PRETRAINED_STATS.get(model_name, (IMAGENET_MEAN, IMAGENET_STD))
        return A.Normalize(mean=mean, std=std)

    return A.Normalize(mean=HAM10000_MEAN, std=HAM10000_STD)


def get_train_transform(config: ExperimentConfig) -> A.Compose:
    """
    Build training augmentation pipeline.

    :param config: experiment config
    :return: training transformation pipeline
    """
    size = config.data.image_size

    return A.Compose(
        [
            A.RandomResizedCrop(size=(size, size), scale=(0.7, 1.0), ratio=(0.75, 1.33), mask_interpolation=cv2.INTER_NEAREST),
            A.D4(p=1),
            A.Affine(
                rotate=(-30, 30),
                scale=(0.9, 1.1),
                shear=(-5, 5),
                border_mode=cv2.BORDER_REFLECT_101,
                mask_interpolation=cv2.INTER_NEAREST,
                p=0.5,
            ),
            A.ColorJitter(brightness=(0.85, 1.15), contrast=(0.8, 1.25), saturation=(0.7, 1.4), hue=(-0.02, 0.02), p=1),
            SyntheticVignette(p=0.3),
            A.GaussianBlur(sigma_limit=(0.1, 1.0), p=0.15),
            A.ImageCompression(quality_range=(75, 95), p=0.15),
            get_normalization(config.model.pretrained, config.model.name),
            ToTensorV2(),
        ]
    )


def get_resize_transforms(size: int, method: str) -> list[A.BasicTransform | A.BaseCompose]:
    """
    Select image resizing method.

    :param size: target image size
    :param method: resizing method
    :return: list of resizing transforms
    :raises: ValueError
    """
    if method == "squash":
        return [A.Resize(height=size, width=size, interpolation=cv2.INTER_AREA, mask_interpolation=cv2.INTER_NEAREST)]
    if method == "center_crop":
        return [
            A.SmallestMaxSize(max_size=size, interpolation=cv2.INTER_AREA, mask_interpolation=cv2.INTER_NEAREST),
            A.CenterCrop(height=size, width=size),
        ]
    if method == "resize_and_pad":
        return [
            A.LongestMaxSize(max_size=size, interpolation=cv2.INTER_AREA, mask_interpolation=cv2.INTER_NEAREST),
            A.PadIfNeeded(min_height=size, min_width=size),
        ]

    raise ValueError(f"invalid: {method}")


def get_eval_transform(config: ExperimentConfig, method: str = "center_crop") -> A.Compose:
    """
    Build evaluation augmentation pipeline.

    :param config: experiment config
    :return: evaluation transformation pipeline
    """
    size = config.data.image_size

    return A.Compose(
        [*get_resize_transforms(size, method), get_normalization(config.model.pretrained, config.model.name), ToTensorV2()]
    )
