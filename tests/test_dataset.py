from collections.abc import Callable

import torch

from lvg.config import ExperimentConfig
from lvg.data.dataset import build_dataloaders


def test_loaders_follow_the_fold_and_append_the_mask(fake_config: Callable[..., ExperimentConfig]) -> None:
    config = fake_config("data.fold=2", "data.use_mask=true")
    loaders = build_dataloaders(config)
    size = config.data.image_size

    assert [len(loaders[name].dataset) for name in ("train", "val", "test")] == [28, 7, 7]
    assert set(loaders["val"].frame["fold"]) == {2}

    images, labels = next(iter(loaders["val"]))
    assert images.shape == (4, 4, size, size)
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64
    assert set(images[:, 3].unique().tolist()) == {0, 1}
