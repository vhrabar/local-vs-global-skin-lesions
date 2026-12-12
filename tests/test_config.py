from pathlib import Path

import pytest

from lvg.config import DATA_ROOT_ENV, ExperimentConfig, apply_overrides, load_config, resolve_data_root
from lvg.run import save_config

REPO = Path(__file__).parents[1]
BASE = REPO / "configs" / "base.toml"


@pytest.fixture
def base(monkeypatch: pytest.MonkeyPatch) -> ExperimentConfig:
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    return load_config(BASE)


def test_overrides_are_typed(base: ExperimentConfig) -> None:
    assert (REPO / base.data.split_file).is_file()

    config = apply_overrides(base, ["train.lr=1e-4", "model.pretrained=false", "data.fold=3"])
    assert config.train.lr == 1e-4
    assert config.model.pretrained is False
    assert config.data.fold == 3


def test_run_name(base: ExperimentConfig) -> None:
    config = apply_overrides(
        base, ["model.name=vit", "model.pretrained=false", "data.use_mask=true", "data.fold=3", "train.seed=3"]
    )
    assert config.run_name == "vit/scratch_mask_fold3_s3"


def test_toml_round_trip(base: ExperimentConfig, tmp_path: Path) -> None:
    config = apply_overrides(base, ["train.lr=1e-05", "model.pretrained=false", 'data.root=C:\\data "quoted"'])
    save_config(config, tmp_path / "config.toml")

    assert load_config(tmp_path / "config.toml") == config


def test_data_root_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    assert resolve_data_root("") == Path("data")

    monkeypatch.setenv(DATA_ROOT_ENV, "/kaggle/input/ham10000")
    assert resolve_data_root("") == Path("/kaggle/input/ham10000")
    assert resolve_data_root("elsewhere") == Path("elsewhere")
    assert load_config(BASE).data.root == "/kaggle/input/ham10000"
    assert load_config(BASE, ["data.root=elsewhere"]).data.root == "elsewhere"
