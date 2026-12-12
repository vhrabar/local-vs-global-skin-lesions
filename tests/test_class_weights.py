import polars as pl
import pytest
import torch

from lvg.data.class_weights import class_weights
from lvg.data.split import CLASSES

COUNTS = (327, 514, 1099, 115, 1113, 6705, 142)


@pytest.fixture
def frame() -> pl.DataFrame:
    return pl.DataFrame({"dx": [dx for dx, n in zip(CLASSES, COUNTS, strict=True) for _ in range(n)]})


@pytest.mark.parametrize("scheme", ["none", "inverse", "sqrt_inverse", "effective_number"])
def test_mean_weight_per_image_is_one(frame: pl.DataFrame, scheme: str) -> None:
    weights = class_weights(frame, scheme)
    n = torch.tensor(COUNTS, dtype=torch.float32)

    assert weights.shape == (len(CLASSES),)
    assert torch.isclose((weights * n).sum() / n.sum(), torch.tensor(1.0))


def test_rarer_classes_get_larger_weights(frame: pl.DataFrame) -> None:
    by_count = torch.tensor(COUNTS).argsort()

    for scheme in ("inverse", "sqrt_inverse", "effective_number"):
        assert torch.all(class_weights(frame, scheme)[by_count].diff() < 0)
    assert torch.equal(class_weights(frame, "none"), torch.ones(len(CLASSES)))
