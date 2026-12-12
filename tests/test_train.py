from collections.abc import Callable
from itertools import pairwise

import pytest

from lvg.config import ExperimentConfig
from lvg.models import build_model
from lvg.train import build_optimizer, build_scheduler


@pytest.mark.parametrize(("warmup_epochs", "first_lr", "peak_step"), [(1, 0.1, 10), (0, 1.0, 0)])
def test_scheduler_warms_up_then_decays(
    fake_config: Callable[..., ExperimentConfig], warmup_epochs: int, first_lr: float, peak_step: int
) -> None:
    config = fake_config("train.lr=1.0", "train.epochs=10", f"train.warmup_epochs={warmup_epochs}")
    optimizer = build_optimizer(config, build_model("stub", pretrained=False))
    scheduler = build_scheduler(config, optimizer, steps_per_epoch=10)
    lrs = []
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert lrs[0] == pytest.approx(first_lr)
    assert lrs[peak_step] == pytest.approx(1.0)
    assert lrs[99] < 0.01
    assert all(a >= b for a, b in pairwise(lrs[peak_step:]))
