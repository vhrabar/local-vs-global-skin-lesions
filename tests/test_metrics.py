import numpy as np
import pytest

from lvg.data.split import CLASSES
from lvg.metrics import (
    aggregate_seed_metrics,
    bootstrap_confidence_intervals,
    classification_metrics,
    lesion_bootstrap_indices,
    paired_bootstrap,
    per_source_metrics,
    rare_class_warnings,
)


def test_perfect_predictions():
    y = np.arange(len(CLASSES))
    proba = np.eye(len(CLASSES))

    results = classification_metrics(y, proba)

    for name in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc"):
        assert results[name] == pytest.approx(1.0)

    assert all(value == 1.0 for value in results["per_class_recall"].values())
    assert all(value == 1.0 for value in results["per_class_auc"].values())

    np.testing.assert_array_equal(results["confusion_matrix"], proba)
    np.testing.assert_array_equal(results["confusion_matrix_normalized"], proba)


def test_missing_classes():
    y = np.array([0, 1])
    proba = np.eye(len(CLASSES))[y]

    results = classification_metrics(y, proba)

    assert results["per_class_auc"]["df"] is None
    assert results["per_class_recall"]["df"] is None
    assert results["accuracy"] == 1.0


def test_lesion_bootstrap():
    lesions = np.array(["A", "A", "B", "C", "C"])

    for idx in lesion_bootstrap_indices(lesions, n_boot=20):
        counts = np.bincount(idx, minlength=len(lesions))

        # Images of the same lesion are always sampled together.
        assert counts[0] == counts[1]
        assert counts[3] == counts[4]
        assert counts[0] + counts[2] + counts[3] == 3


def test_bootstrap_confidence_intervals():
    y = np.arange(len(CLASSES))
    proba = np.eye(len(CLASSES))
    lesions = np.arange(len(y))

    results = bootstrap_confidence_intervals(y, proba, lesions, n_boot=20)

    assert results["accuracy"]["lower"] == pytest.approx(1.0)
    assert results["accuracy"]["upper"] == pytest.approx(1.0)


def test_paired_bootstrap():
    y = np.arange(len(CLASSES))
    proba = np.eye(len(CLASSES))
    lesions = np.arange(len(y))

    results = paired_bootstrap(y, proba, proba, lesions, n_boot=20)

    for result in results.values():
        assert result["difference"] == pytest.approx(0.0)
        assert result["lower"] == pytest.approx(0.0)
        assert result["upper"] == pytest.approx(0.0)


def test_aggregate_seed_metrics():
    y = np.arange(len(CLASSES))
    proba = np.eye(len(CLASSES))

    first = classification_metrics(y, proba)
    second = classification_metrics(y, np.roll(proba, 1, axis=1))

    results = aggregate_seed_metrics([first, second])

    assert results["accuracy"]["mean"] == pytest.approx(0.5)
    assert results["accuracy"]["std"] == pytest.approx(np.sqrt(0.5))


def test_per_source_and_rare_classes():
    y = np.array([CLASSES.index("df"), CLASSES.index("vasc")])
    proba = np.eye(len(CLASSES))[y]
    lesions = np.array(["A", "B"])
    sources = np.array(["rosendahl", "vidir_modern"])

    results = per_source_metrics(y, proba, lesions, sources)
    warnings = rare_class_warnings(y, lesions)

    assert set(results) == {"rosendahl", "vidir_modern"}
    assert results["rosendahl"]["accuracy"] == 1.0

    for dx in ("df", "vasc"):
        assert warnings[dx]["high_variance"]
        assert warnings[dx]["n_lesions"] == 1
