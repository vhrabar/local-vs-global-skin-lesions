"""
Layout of runs/<run_name>/:
    config.toml                 resolved config, loadable with lvg.config.load_config
    history.csv                 one row per epoch, with val metrics
    last.pt, best.pt            final weights, weights with best val macro-F1
    predictions_<split>.csv     image_id, lesion_id, dx, y_true and one probability per class
    evaluation_<split>.json     metrics, lesion-level bootstrap CIs, per-source metrics
"""

import csv
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from lvg.config import ExperimentConfig
from lvg.data.split import CLASSES

RUNS_ROOT = Path("runs")
CONFIG_FILE = "config.toml"
HISTORY_FILE = "history.csv"


def create_run_dir(config: ExperimentConfig, root: Path = RUNS_ROOT, force: bool = False) -> Path:
    """
    Create runs/<run_name>/ and write config.toml.

    :param config: resolved experiment config
    :param root: parent directory of all runs
    :param force: delete an existing run directory of the same name instead of failing
    :return: run directory
    """
    run_dir = root / config.run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        if not force:
            raise FileExistsError(f"{run_dir} was laredy run")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    save_config(config, run_dir / CONFIG_FILE)
    return run_dir


def save_config(config: ExperimentConfig, path: Path) -> None:
    """
    Write the config as TOML

    :param config: experiment config
    :param path: output file
    """
    path.write_text(to_toml(config.to_dict()))


def to_toml(sections: Mapping[str, Mapping[str, Any]]) -> str:
    """
    RAW values -> TOML

    :param sections: one mapping per section
    :return: TOML text
    """
    lines = []
    for section, values in sections.items():
        lines.append(f"[{section}]")
        lines.extend(f"{key} = {_toml_value(value)}" for key, value in values.items())
        lines.append("")
    return "\n".join(lines)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    raise TypeError(f"unsupported TOML value: {value!r}")


def append_history(run_dir: Path, row: Mapping[str, float | bool | None]) -> None:
    """
    Append one epoch to history.csv, writing the header on the first call.

    :param run_dir: run directory
    :param row: epoch metrics, same keys every epoch
    """
    path = run_dir / HISTORY_FILE
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_predictions(path: Path, frame: pl.DataFrame, proba: np.ndarray, y_true: np.ndarray) -> None:
    """
    Write per-image predictions so metrics and bootstrap CIs can be recomputed without retraining.

    :param path: output CSV
    :param frame: images in loader order, i.e. loader.dataset.frame of an unshuffled loader
    :param proba: softmax probabilities of shape (N, len(CLASSES)), in loader order
    :param y_true: labels in loader order
    """

    frame.select("image_id", "lesion_id", "dx").with_columns(
        pl.Series("y_true", y_true, dtype=pl.Int8),
        *(pl.Series(f"p_{dx}", proba[:, i], dtype=pl.Float32) for i, dx in enumerate(CLASSES)),
    ).write_csv(path)
