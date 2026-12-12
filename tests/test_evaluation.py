import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lvg.data.split import CLASSES
from lvg.evaluation import (
    compare_predictions,
    evaluate_predictions,
    export_results_table,
    load_predictions,
    save_evaluation,
)


@pytest.fixture
def prediction_files(tmp_path):
    y = np.arange(len(CLASSES))
    proba = np.eye(len(CLASSES))

    predictions = pl.DataFrame(
        {
            "image_id": [f"IMG_{i}" for i in y],
            "lesion_id": [f"HAM_{i}" for i in y],
            "dx": list(CLASSES),
            "y_true": y,
            **{f"p_{dx}": proba[:, i] for i, dx in enumerate(CLASSES)},
        }
    )

    metadata = predictions.select("image_id", "lesion_id", "dx").with_columns(
        pl.lit("rosendahl").alias("dataset"),
        pl.lit("test").alias("split"),
    )

    predictions_path = tmp_path / "predictions_test.csv"
    split_path = tmp_path / "split.csv"

    predictions.write_csv(predictions_path)
    metadata.write_csv(split_path)

    return predictions_path, split_path


def test_evaluate_predictions(prediction_files):
    predictions_path, split_path = prediction_files

    results = evaluate_predictions(predictions_path, split_path, n_boot=10)

    assert results["metrics"]["accuracy"] == 1.0
    assert results["metrics"]["macro_f1"] == 1.0
    assert results["n_lesions"] == len(CLASSES)
    assert "rosendahl" in results["per_source"]
    assert results["rare_class_warnings"]["df"]["high_variance"]
    assert results["rare_class_warnings"]["vasc"]["high_variance"]


def test_export_results_table(prediction_files, tmp_path):
    predictions_path, split_path = prediction_files
    results = evaluate_predictions(predictions_path, split_path, n_boot=10)

    runs_root = tmp_path / "runs"

    for seed in (0, 1):
        run_dir = runs_root / "resnet18" / f"pt_rgb_fold0_s{seed}"
        run_dir.mkdir(parents=True)

        config_path = run_dir / "config.toml"
        shutil.copyfile(Path("configs/base.toml"), config_path)

        config = config_path.read_text(encoding="utf-8")
        config_path.write_text(
            config.replace("seed = 0", f"seed = {seed}"),
            encoding="utf-8",
        )

        save_evaluation(results, run_dir / "evaluation_test.json")

    output_path = runs_root / "results.csv"
    table = export_results_table(runs_root, output_path)

    assert output_path.exists()
    assert table.height == 2
    assert table["accuracy_mean"].to_list() == [1.0, 1.0]
    assert table["accuracy_std"].to_list() == [0.0, 0.0]
    assert table["n_seeds"].to_list() == [2, 2]


def test_compare_predictions(prediction_files):
    predictions_path, split_path = prediction_files

    results = compare_predictions(
        predictions_path,
        predictions_path,
        split_path,
        n_boot=10,
    )

    assert results["comparison"]["macro_f1"]["difference"] == 0.0
    assert results["comparison"]["macro_f1"]["lower"] == 0.0
    assert results["comparison"]["macro_f1"]["upper"] == 0.0


def test_missing_metadata(prediction_files):
    predictions_path, split_path = prediction_files

    metadata = pl.read_csv(split_path)
    metadata.head(1).write_csv(split_path)

    with pytest.raises(ValueError, match="Missing image metadata"):
        load_predictions(predictions_path, split_path)
