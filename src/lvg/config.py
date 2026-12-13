"""
Experiment configuration as frozen DCs
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

DATA_ROOT_ENV = "LVG_DATA_ROOT"
DEFAULT_DATA_ROOT = "data"


@dataclass(frozen=True)
class DataConfig:
    root: str
    split_file: str
    fold: int
    image_size: int
    use_mask: bool
    num_workers: int


@dataclass(frozen=True)
class ModelConfig:
    name: str
    pretrained: bool
    drop_path: float = 0.0


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    epochs: int
    batch_size: int
    optimizer: str
    lr: float
    weight_decay: float
    warmup_epochs: int
    grad_clip: float
    amp: bool
    class_weights: str
    early_stopping_patience: int
    deterministic: bool
    min_epochs: int = 0
    label_smoothing: float = 0.0


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig
    model: ModelConfig
    train: TrainConfig

    @property
    def run_name(self) -> str:
        """
        Run directory name
        """

        return f"{self.model.name}/{'pt' if self.model.pretrained else 'scratch'}_{'mask' if self.data.use_mask else 'rgb'}_fold{self.data.fold}_s{self.train.seed}"

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Mapping[str, Any]]) -> ExperimentConfig:
        """
        Build a config from source preset

        :param raw: one mapping per section
        :return: config
        """
        return cls(data=DataConfig(**raw["data"]), model=ModelConfig(**raw["model"]), train=TrainConfig(**raw["train"]))


def load_config(path: Path, overrides: Sequence[str] = ()) -> ExperimentConfig:
    """
    Load a TOML config -> apply overrrides and rsolve

    :param path: TOML file, may inherit from another one with `extends`
    :param overrides:
    :return: resolved config
    """
    config = ExperimentConfig.from_dict(read_toml(path))
    config = apply_overrides(config, overrides)
    return replace(config, data=replace(config.data, root=str(resolve_data_root(config.data.root))))


def read_toml(path: Path) -> dict[str, dict[str, Any]]:
    """
    Read a TOML config; a top-level `extends = "other.toml"` (relative to this file) is read first and this file's
    values replace its values key by key, so a child only lists what differs.

    :param path: TOML file
    :return: one mapping per section
    """
    with path.open("rb") as f:
        raw = tomllib.load(f)
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    merged = read_toml(path.parent / parent)
    for section, values in raw.items():
        merged.setdefault(section, {}).update(values)
    return merged


def apply_overrides(config: ExperimentConfig, overrides: Sequence[str]) -> ExperimentConfig:
    """
    Return a copy of the config with section.key=value overrides applied.

    :param config: config to start from
    :param overrides: e.g. as section.key=value
    :return: new config
    """
    raw = config.to_dict()
    for override in overrides:
        path, _, text = override.partition("=")
        section, _, key = path.partition(".")
        kind = type(raw[section][key])
        raw[section][key] = text.lower() == "true" if kind is bool else kind(text)
    return ExperimentConfig.from_dict(raw)


def resolve_data_root(root: str = "") -> Path:
    """
    Data root: the configured value -> $LVG_DATA_ROOT -> data/.

    :param root: data.root from the config
    :return: dataset directory
    """
    return Path(root or os.environ.get(DATA_ROOT_ENV) or DEFAULT_DATA_ROOT)
