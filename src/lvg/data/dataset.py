"""
HAM10000 dataset and dataloaders for one CV fold.
"""

import random
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import polars as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from lvg.config import ExperimentConfig
from lvg.data.augmentations import get_eval_transform, get_train_transform
from lvg.data.split import CLASSES, select_fold

IMAGE_GLOB = "HAM10000_images_part_*/*.jpg"
MASK_DIR = "HAM10000_segmentations_lesion_tschandl"


class HAM10kDataset(Dataset[tuple[torch.Tensor, int]]):
    """
    Returns (image, label).

    With use_mask the lesion mask (0/1) is appended as a 4th channel.
    """

    def __init__(self, frame: pl.DataFrame, root: Path, transform: A.Compose, use_mask: bool = False) -> None:
        self.frame = frame
        self.root = root
        self.transform = transform
        self.use_mask = use_mask
        self.image_ids = frame["image_id"].to_list()
        self.labels = [CLASSES.index(dx) for dx in frame["dx"].to_list()]
        self.image_paths = {path.stem: path for path in root.glob(IMAGE_GLOB)}

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_id = self.image_ids[index]
        image = np.array(Image.open(self.image_paths[image_id]).convert("RGB"))
        if not self.use_mask:
            return self.transform(image=image)["image"], self.labels[index]

        mask = np.array(Image.open(self.root / MASK_DIR / f"{image_id}_segmentation.png").convert("L"))
        out = self.transform(image=image, mask=mask)
        return torch.cat([out["image"], (out["mask"] > 0).unsqueeze(0).to(out["image"].dtype)]), self.labels[index]


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)  # noqa: NPY002
    random.seed(seed)


class HAM10kLoader(DataLoader[tuple[torch.Tensor, int]]):
    """
    HAM10kDataset Loader
    """

    dataset: HAM10kDataset  # pyrefly: ignore[bad-override-mutable-attribute]

    def __init__(self, dataset: HAM10kDataset, **kwargs: Any) -> None:
        super().__init__(dataset, **kwargs)
        self.frame = dataset.frame


def build_dataloaders(config: ExperimentConfig) -> dict[str, HAM10kLoader]:
    """
    TrVTe loaders for config.data.fold.

    Tr is shuffled, V & Te batches follow the row order of loader.frame.

    :param config: experiment config
    :return: dict of DLs coded bz name
    """
    root = Path(config.data.root)
    frames = select_fold(pl.read_csv(config.data.split_file), config.data.fold)
    generator = torch.Generator().manual_seed(config.train.seed)

    # TODO: wire transforms @alenjurina, @antoniotolic #5
    transforms = {"train": get_train_transform(config), "val": get_eval_transform(config), "test": get_eval_transform(config)}
    return {
        name: HAM10kLoader(
            HAM10kDataset(frame, root, transforms[name], config.data.use_mask),
            batch_size=config.train.batch_size,
            shuffle=name == "train",
            num_workers=config.data.num_workers,
            worker_init_fn=seed_worker,
            generator=generator,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=config.data.num_workers > 0,
        )
        for name, frame in zip(("train", "val", "test"), frames, strict=True)
    }
