"""Classification metrics and statistical evaluation."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from lvg.data.split import CLASSES

LABELS = np.arange(len(CLASSES))
METRIC_NAMES = ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc")
RARE_CLASSES = ("df", "vasc")


def classification_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Compute classification metrics."""
    y_pred = proba.argmax(axis=1)
    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)

    per_class_auc: dict[str, float | None] = {}
    for i, dx in enumerate(CLASSES):
        mask = y_true == i
        per_class_auc[dx] = float(roc_auc_score(mask, proba[:, i])) if mask.any() and not mask.all() else None

    valid_auc = [value for value in per_class_auc.values() if value is not None]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(np.mean(recalls[np.isin(LABELS, y_true)])),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_auc": float(np.mean(valid_auc)) if valid_auc else None,
        "per_class_auc": per_class_auc,
        "per_class_recall": {dx: float(recalls[i]) if np.any(y_true == i) else None for i, dx in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "confusion_matrix_normalized": confusion_matrix(y_true, y_pred, labels=LABELS, normalize="true").tolist(),
    }


def scalar_metrics(metrics: dict) -> dict:
    """Extract scalar metrics for statistical analysis and CSV export."""
    return {
        **{name: metrics[name] for name in METRIC_NAMES},
        **{f"recall_{dx}": value for dx, value in metrics["per_class_recall"].items()},
        **{f"auc_{dx}": value for dx, value in metrics["per_class_auc"].items()},
    }


def lesion_bootstrap_indices(lesion_ids: np.ndarray, n_boot: int = 1000, seed: int = 42):
    """Resample lesions with replacement, keeping all their images together."""
    rng = np.random.default_rng(seed)
    unique, codes = np.unique(lesion_ids, return_inverse=True)
    members = [np.flatnonzero(codes == i) for i in range(len(unique))]

    for _ in range(n_boot):
        sampled = rng.integers(0, len(unique), size=len(unique))
        yield np.concatenate([members[i] for i in sampled])


def confidence_interval(values: list) -> dict:
    """Compute a percentile-based 95% confidence interval."""
    valid = [value for value in values if value is not None]

    if not valid:
        return {"lower": None, "upper": None, "n_valid": 0}

    lower, upper = np.percentile(valid, [2.5, 97.5])
    return {"lower": float(lower), "upper": float(upper), "n_valid": len(valid)}


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    proba: np.ndarray,
    lesion_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute lesion-level bootstrap confidence intervals."""
    samples = [
        scalar_metrics(classification_metrics(y_true[idx], proba[idx]))
        for idx in lesion_bootstrap_indices(lesion_ids, n_boot, seed)
    ]

    return {name: confidence_interval([sample[name] for sample in samples]) for name in samples[0]}


def paired_bootstrap(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    lesion_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compare two models using the same bootstrap samples."""
    differences: dict[str, list] = {name: [] for name in METRIC_NAMES}

    for idx in lesion_bootstrap_indices(lesion_ids, n_boot, seed):
        a = classification_metrics(y_true[idx], proba_a[idx])
        b = classification_metrics(y_true[idx], proba_b[idx])

        for name in METRIC_NAMES:
            if a[name] is not None and b[name] is not None:
                differences[name].append(b[name] - a[name])

    a = classification_metrics(y_true, proba_a)
    b = classification_metrics(y_true, proba_b)

    return {
        name: {
            "difference": b[name] - a[name] if a[name] is not None and b[name] is not None else None,
            **confidence_interval(differences[name]),
        }
        for name in METRIC_NAMES
    }


def aggregate_seed_metrics(runs: list[dict]) -> dict:
    """Compute the mean and standard deviation across seeds."""
    samples = [scalar_metrics(run) for run in runs]
    results = {}

    for name in samples[0]:
        values = [sample[name] for sample in samples if sample[name] is not None]
        results[name] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }

    return results


def per_source_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    lesion_ids: np.ndarray,
    sources: np.ndarray,
) -> dict:
    """Compute metrics separately for each data source."""
    results = {}

    for source in np.unique(sources):
        mask = sources == source
        results[str(source)] = {
            "n_images": int(mask.sum()),
            "n_lesions": len(np.unique(lesion_ids[mask])),
            **classification_metrics(y_true[mask], proba[mask]),
            "rare_class_warnings": rare_class_warnings(y_true[mask], lesion_ids[mask]),
        }

    return results


def rare_class_warnings(y_true: np.ndarray, lesion_ids: np.ndarray) -> dict:
    """Flag rare classes as high-variance."""
    return {
        dx: {
            "n_lesions": len(np.unique(lesion_ids[y_true == CLASSES.index(dx)])),
            "high_variance": True,
        }
        for dx in RARE_CLASSES
    }
