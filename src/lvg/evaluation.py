"""Evaluate models from saved predictions."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from lvg.config import load_config
from lvg.data.split import CLASSES
from lvg.metrics import (
    aggregate_seed_metrics,
    bootstrap_confidence_intervals,
    classification_metrics,
    paired_bootstrap,
    per_source_metrics,
    rare_class_warnings,
    scalar_metrics,
)

PROBA_COLUMNS = [f"p_{dx}" for dx in CLASSES]


def load_predictions(predictions_path: Path, split_path: Path) -> pl.DataFrame:
    """Load predictions and attach the source of each image."""
    predictions = pl.read_csv(predictions_path)
    metadata = pl.read_csv(split_path).select("image_id", "dataset")

    frame = predictions.join(metadata, on="image_id", how="left", validate="1:1").sort("image_id")

    if frame["dataset"].null_count():
        raise ValueError("Missing image metadata")

    return frame


def evaluate_predictions(
    predictions_path: Path,
    split_path: Path,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute metrics from saved predictions."""
    frame = load_predictions(predictions_path, split_path)

    y_true = frame["y_true"].to_numpy()
    proba = frame.select(PROBA_COLUMNS).to_numpy()
    lesion_ids = frame["lesion_id"].to_numpy()
    sources = frame["dataset"].to_numpy()

    return {
        "classes": list(CLASSES),
        "n_images": frame.height,
        "n_lesions": len(np.unique(lesion_ids)),
        "n_boot": n_boot,
        "bootstrap_seed": seed,
        "metrics": classification_metrics(y_true, proba),
        "confidence_intervals": bootstrap_confidence_intervals(y_true, proba, lesion_ids, n_boot, seed),
        "per_source": per_source_metrics(y_true, proba, lesion_ids, sources),
        "rare_class_warnings": rare_class_warnings(y_true, lesion_ids),
    }


def save_evaluation(results: dict, path: Path) -> None:
    """Save evaluation results as JSON."""
    path.write_text(json.dumps(results, indent=4, allow_nan=False), encoding="utf-8")


def evaluate_run(
    run_dir: Path,
    split: str = "test",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Evaluate a saved experiment without retraining."""
    config = load_config(run_dir / "config.toml")
    results = evaluate_predictions(
        run_dir / f"predictions_{split}.csv",
        Path(config.data.split_file),
        n_boot,
        seed,
    )

    save_evaluation(results, run_dir / f"evaluation_{split}.json")
    return results


def export_results_table(
    runs_root: Path,
    output_path: Path,
    split: str = "test",
) -> pl.DataFrame:
    """Export run results and statistics across folds and seeds."""
    rows = []
    groups = {}

    for path in sorted(runs_root.glob(f"*/*/evaluation_{split}.json")):
        config = load_config(path.parent / "config.toml")
        results = json.loads(path.read_text(encoding="utf-8"))

        settings = config.to_dict()
        settings["train"].pop("seed")
        settings["data"].pop("fold")
        group = json.dumps(settings, sort_keys=True)

        row = {
            "run_name": path.parent.relative_to(runs_root).as_posix(),
            "model": config.model.name,
            "initialization": "pretrained" if config.model.pretrained else "scratch",
            "use_mask": config.data.use_mask,
            "fold": config.data.fold,
            "seed": config.train.seed,
            "split": split,
            "df_high_variance": True,
            "vasc_high_variance": True,
            **scalar_metrics(results["metrics"]),
        }

        for name, interval in results["confidence_intervals"].items():
            row[f"{name}_ci_lower"] = interval["lower"]
            row[f"{name}_ci_upper"] = interval["upper"]

        groups.setdefault(group, []).append((row, results["metrics"]))
        rows.append(row)

    if not rows:
        raise ValueError("No evaluated runs found")

    # Aggregate runs with identical settings except for the fold and seed.
    for runs in groups.values():
        aggregated = aggregate_seed_metrics([metrics for _, metrics in runs])

        for row, _ in runs:
            row["n_folds"] = len({r["fold"] for r, _ in runs})
            row["n_seeds"] = len({r["seed"] for r, _ in runs})

            for name, stats in aggregated.items():
                row[f"{name}_mean"] = stats["mean"]
                row[f"{name}_std"] = stats["std"]

    frame = pl.DataFrame(rows, infer_schema_length=None)
    frame.write_csv(output_path)
    return frame


def compare_predictions(
    predictions_a: Path,
    predictions_b: Path,
    split_path: Path,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compare two models evaluated on the same images."""
    a = load_predictions(predictions_a, split_path)
    b = load_predictions(predictions_b, split_path)

    for column in ("image_id", "lesion_id", "y_true"):
        if a[column].to_list() != b[column].to_list():
            raise ValueError("Models must use the same evaluation data")

    y_true = a["y_true"].to_numpy()
    lesion_ids = a["lesion_id"].to_numpy()

    return {
        "model_a": str(predictions_a),
        "model_b": str(predictions_b),
        "n_boot": n_boot,
        "bootstrap_seed": seed,
        "comparison": paired_bootstrap(
            y_true,
            a.select(PROBA_COLUMNS).to_numpy(),
            b.select(PROBA_COLUMNS).to_numpy(),
            lesion_ids,
            n_boot,
            seed,
        ),
        "rare_class_warnings": rare_class_warnings(y_true, lesion_ids),
    }
