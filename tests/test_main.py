from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from lvg.data.split import CLASSES
from lvg.main import train

BASE = Path(__file__).parents[1] / "configs" / "base.toml"
RUN_FILES = (
    "config.toml",
    "history.csv",
    "last.pt",
    "best.pt",
    "benchmark.json",
    "predictions_val.csv",
    "predictions_test.csv",
    "evaluation_val.json",
    "evaluation_test.json",
)


def test_train_writes_a_complete_run(fake_overrides: list[str], tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    overrides = [*fake_overrides, "model.name=stub", "train.epochs=1", "train.warmup_epochs=1", "train.class_weights=inverse"]

    train(Namespace(config=BASE, overrides=overrides, device="cpu", runs_root=runs, force=False, n_boot=10))

    run_dir = runs / "stub" / "pt_rgb_fold0_s0"
    for name in RUN_FILES:
        assert (run_dir / name).is_file(), name

    assert np.isfinite(pl.read_csv(run_dir / "history.csv").select("train_loss", "val_loss").to_numpy()).all()
    assert torch.load(run_dir / "last.pt")["bias"].abs().sum() > 0

    predictions = pl.read_csv(run_dir / "predictions_test.csv")
    assert predictions.height == len(CLASSES)
    assert predictions["y_true"].to_list() == [CLASSES.index(dx) for dx in predictions["dx"]]
    assert np.allclose(predictions.select(f"p_{dx}" for dx in CLASSES).sum_horizontal().to_numpy(), 1, atol=1e-4)
    assert pl.read_csv(runs / "results_test.csv").height == 1
