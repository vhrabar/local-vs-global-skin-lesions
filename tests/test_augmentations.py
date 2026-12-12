"""
1. output shape and dtype
2. mask stays binary
3. mask stays aligned with the image
4. eval transform is deterministic

- env LVG_DATA_ROOT = "data/HAM10000"
"""

from pathlib import Path

import albumentations as A
import numpy as np
import polars as pl
import pytest
import torch
from albumentations.pytorch import ToTensorV2
from numpy.typing import NDArray
from PIL import Image

from lvg.config import ExperimentConfig, load_config
from lvg.data.augmentations import get_eval_transform, get_resize_transforms, get_train_transform
from lvg.data.dataset import IMAGE_GLOB, MASK_DIR, HAM10kDataset
from lvg.data.split import CLASSES

REPO_ROOT = Path(__file__).resolve().parents[1]
RESIZE_METHODS = ("squash", "center_crop", "resize_and_pad")
NUM_IMAGES = 20  # real images used in the tests (random, but always the same ones)
SIZE = 224


def _config(*, use_mask: bool) -> ExperimentConfig:
    mask = "true" if use_mask else "false"
    return load_config(REPO_ROOT / "configs" / "base.toml", overrides=["data.num_workers=0", f"data.use_mask={mask}"])


def _overlap(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float:
    """
    IoU of two masks: 1.0 = identical, 0.0 = no overlap.
    """
    return float(np.logical_and(a, b).sum() / np.logical_or(a, b).sum())


def _lesion_is_visible(mask: NDArray[np.uint8]) -> bool:
    """
    After cropping the lesion can almost disappear, and then the overlap says nothing, so such cases are skipped.
    """
    return bool(0.02 < (mask > 127).mean() < 0.9)


@pytest.fixture(scope="module")
def real_root() -> Path:
    root = Path(_config(use_mask=False).data.root).resolve()
    if not (root / MASK_DIR).is_dir() or not (root / "HAM10000_metadata.csv").is_file():
        pytest.skip(f"HAM10000 data not found in {root}; set LVG_DATA_ROOT")
    return root


@pytest.fixture(scope="module")
def frame(real_root: Path) -> pl.DataFrame:
    return pl.read_csv(real_root / "HAM10000_metadata.csv").select("image_id", "dx").sample(n=NUM_IMAGES, seed=0)


@pytest.fixture(scope="module")
def pairs(real_root: Path, frame: pl.DataFrame) -> list[tuple[NDArray[np.uint8], NDArray[np.uint8]]]:
    """
    (image, mask) pairs as they are on disk: image H x W x 3, mask H x W with values 0 / 255.
    """
    paths = {path.stem: path for path in real_root.glob(IMAGE_GLOB)}
    result = []
    for image_id in frame["image_id"]:
        image = np.array(Image.open(paths[image_id]).convert("RGB"))
        mask = np.array(Image.open(real_root / MASK_DIR / f"{image_id}_segmentation.png").convert("L"))
        result.append((image, mask))
    return result


# Data


def test_masks_match_images_and_are_binary(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]]) -> None:
    for image, mask in pairs:
        assert mask.shape == image.shape[:2]
        assert set(np.unique(mask).tolist()) <= {0, 255}


# 1. output shape and dtype


def test_train_output_shape_and_dtype(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]]) -> None:
    train = get_train_transform(_config(use_mask=True))
    for image, mask in pairs:
        out = train(image=image, mask=mask)
        assert out["image"].shape == (3, SIZE, SIZE)
        assert out["image"].dtype == torch.float32
        assert out["mask"].shape == (SIZE, SIZE)
        assert out["mask"].dtype == torch.uint8


@pytest.mark.parametrize("method", RESIZE_METHODS)
def test_eval_output_shape_and_dtype(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]], method: str) -> None:
    evaluate = get_eval_transform(_config(use_mask=True), method)
    for image, mask in pairs:
        out = evaluate(image=image, mask=mask)
        assert out["image"].shape == (3, SIZE, SIZE)
        assert out["image"].dtype == torch.float32
        assert out["mask"].shape == (SIZE, SIZE)
        assert out["mask"].dtype == torch.uint8


@pytest.mark.parametrize("use_mask", [False, True], ids=["rgb", "rgb+mask"])
def test_dataset_output(real_root: Path, frame: pl.DataFrame, use_mask: bool) -> None:
    config = _config(use_mask=use_mask)
    for transform in (get_train_transform(config), get_eval_transform(config)):
        dataset = HAM10kDataset(frame, real_root, transform, use_mask=use_mask)
        for index in range(len(dataset)):
            tensor, label = dataset[index]
            assert tensor.shape == (4 if use_mask else 3, SIZE, SIZE)
            assert tensor.dtype == torch.float32
            assert label == CLASSES.index(frame["dx"][index])
            if use_mask:
                assert set(torch.unique(tensor[3]).tolist()) <= {0.0, 1.0}  # 4th channel is the 0/1 mask


# 2. mask stays binary


def test_train_mask_stays_binary(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]]) -> None:
    train = get_train_transform(_config(use_mask=True))
    for image, mask in pairs:
        for _ in range(10):  # augmentations are random, so try several draws
            out = train(image=image, mask=mask)
            assert set(torch.unique(out["mask"]).tolist()) <= {0, 255}


@pytest.mark.parametrize("method", RESIZE_METHODS)
def test_eval_mask_stays_binary(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]], method: str) -> None:
    evaluate = get_eval_transform(_config(use_mask=True), method)
    for image, mask in pairs:
        out = evaluate(image=image, mask=mask)
        assert set(torch.unique(out["mask"]).tolist()) <= {0, 255}


# 3. mask stays aligned with the image
# We can use mask itself as the image (white lesion on black)
# "image" and the transformed mask must still show the same lesion


@pytest.mark.parametrize("method", RESIZE_METHODS)
def test_eval_resize_keeps_mask_aligned(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]], method: str) -> None:
    resize = A.Compose(get_resize_transforms(SIZE, method))
    overlaps = []
    for _, mask in pairs:
        out = resize(image=np.repeat(mask[..., None], 3, axis=2), mask=mask)
        if _lesion_is_visible(out["mask"]):
            overlaps.append(_overlap(out["image"][..., 0] > 127, out["mask"] > 127))

    assert len(overlaps) > 0
    assert np.mean(overlaps) > 0.9


def test_train_geometric_transforms_keep_mask_aligned(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]]) -> None:
    # only the transforms that move pixels (crop, flips/rotations, affine), colour transforms cannot misalign anything
    train = get_train_transform(_config(use_mask=True))
    geometric = A.Compose([t for t in train.transforms if isinstance(t, A.DualTransform) and not isinstance(t, ToTensorV2)])

    overlaps = []
    for _, mask in pairs:
        for _ in range(10):
            out = geometric(image=np.repeat(mask[..., None], 3, axis=2), mask=mask)
            if _lesion_is_visible(out["mask"]):
                overlaps.append(_overlap(out["image"][..., 0] > 127, out["mask"] > 127))

    assert len(overlaps) > 0
    assert np.mean(overlaps) > 0.9


# 4. eval transform is deterministic


@pytest.mark.parametrize("method", RESIZE_METHODS)
def test_eval_is_deterministic(pairs: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]], method: str) -> None:
    evaluate = get_eval_transform(_config(use_mask=True), method)
    for image, mask in pairs:
        first = evaluate(image=image, mask=mask)
        second = evaluate(image=image, mask=mask)
        assert torch.equal(first["image"], second["image"])
        assert torch.equal(first["mask"], second["mask"])
