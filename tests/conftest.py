from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PIL import Image

from lvg.config import ExperimentConfig, load_config
from lvg.data.dataset import MASK_DIR
from lvg.data.split import CLASSES, SPLIT_COLUMNS

BASE = Path(__file__).parents[1] / "configs" / "base.toml"


@pytest.fixture
def fake_ham(tmp_path: Path) -> Path:
    """
    Tiny HAM10k layout
    """
    images, masks = tmp_path / "HAM10000_images_part_1", tmp_path / MASK_DIR
    images.mkdir()
    masks.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for dx in CLASSES:
        for i in range(6):
            image_id = f"ISIC_{dx}_{i}"
            Image.fromarray(rng.integers(0, 256, (45, 60, 3), dtype=np.uint8)).save(images / f"{image_id}.jpg")
            mask = np.zeros((45, 60), dtype=np.uint8)
            mask[10:35, 15:45] = 255
            Image.fromarray(mask).save(masks / f"{image_id}_segmentation.png")
            split, fold = ("train", i) if i < 5 else ("test", None)
            rows.append((image_id, f"HAM_{dx}_{i}", dx, "synthetic", split, fold))

    pl.DataFrame(rows, schema=list(SPLIT_COLUMNS), orient="row").write_csv(tmp_path / "split.csv")
    return tmp_path


@pytest.fixture
def fake_overrides(fake_ham: Path) -> list[str]:
    """
    overiide pipeline towards faux ds
    """
    return [
        f"data.root={fake_ham}",
        f"data.split_file={fake_ham / 'split.csv'}",
        "data.num_workers=0",
        "data.image_size=32",
        "train.batch_size=4",
    ]


@pytest.fixture
def fake_config(fake_overrides: list[str]) -> Callable[..., ExperimentConfig]:
    """
    override pipeline towards faux toml
    """

    def make(*overrides: str) -> ExperimentConfig:
        return load_config(BASE, [*fake_overrides, *overrides])

    return make
