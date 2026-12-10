"""Unit and synthetic-scenario integration tests for discrimination metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import discrimination
from src.data_validation import (
    analyze_panel_mechanics,
    load_panel,
    select_primary_cohort,
)
from src.discrimination import (
    bootstrap_auc_ci,
    classification_diagnostics,
    compute_discrimination,
    threshold_diagnostics,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def small_sample():
    """Three defaults and three non-defaults, including a tied score."""
    return np.array([0, 0, 1, 0, 1, 1]), np.array([0.1, 0.2, 0.2, 0.3, 0.5, 0.8])


def test_manual_rank_metrics(small_sample):
    y, scores = small_sample
    metrics, _, _ = compute_discrimination(y, scores)
    # The three defaults win 1.5, 3 and 3 of their pairwise comparisons.
    assert metrics["auc"] == pytest.approx(7.5 / 9)
    assert metrics["gini"] == pytest.approx(2 / 3)
    assert metrics["ks"] == pytest.approx(2 / 3)
    assert metrics["ks_threshold"] == 0.5
    # At successive recall increases, precision is 1, 1 and 3/5.
    assert metrics["average_precision"] == pytest.approx(13 / 15)
    assert metrics["default_prevalence"] == 0.5


def test_roc_and_pr_curves(small_sample):
    y, scores = small_sample
    metrics, roc, pr = compute_discrimination(y, scores)
    np.testing.assert_array_equal(roc["threshold"], [np.inf, 0.8, 0.5, 0.3, 0.2, 0.1])
    np.testing.assert_allclose(roc["tpr"], [0, 1 / 3, 2 / 3, 2 / 3, 1, 1])
    np.testing.assert_allclose(roc["fpr"], [0, 0, 0, 1 / 3, 2 / 3, 1])
    np.testing.assert_array_equal(pr["threshold"].iloc[:-1], [0.1, 0.2, 0.3, 0.5, 0.8])
    assert np.isnan(pr["threshold"].iloc[-1])
    np.testing.assert_allclose(pr["precision"], [0.5, 0.6, 2 / 3, 1, 1, 1])
    np.testing.assert_allclose(pr["recall"], [1, 1, 2 / 3, 2 / 3, 1 / 3, 0])
    point = pr.loc[pr["threshold"].eq(metrics["ks_threshold"])].iloc[0]
    assert point["precision"] == 1
    assert point["recall"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "scores,auc,ks,cutoff,ap",
    [
        ([0.9, 0.1], 0, 0, None, 0.5),
        ([0.3, 0.3], 0.5, 0, None, 0.5),
        ([0.1, 0.9], 1, 1, 0.9, 1),
    ],
)
def test_extreme_rank_cases(scores, auc, ks, cutoff, ap):
    y = [0, 1]
    metrics, _, pr = compute_discrimination(y, scores)
    assert metrics["auc"] == auc
    assert metrics["gini"] == 2 * auc - 1
    assert metrics["ks"] == ks
    assert metrics["ks_threshold"] == cutoff
    assert metrics["average_precision"] == ap
    assert np.isnan(pr["threshold"].iloc[-1])
    diagnostics = classification_diagnostics(y, scores, cutoff)
    if cutoff is None:
        assert diagnostics is None
    else:
        assert (diagnostics["tn"], diagnostics["tp"]) == (1, 1)


def test_auc_half_does_not_imply_zero_ks():
    metrics, _, _ = compute_discrimination([1, 0, 0, 1], [0.1, 0.2, 0.3, 0.4])
    assert metrics["auc"] == 0.5
    assert metrics["ks"] == 0.5
    assert metrics["ks_threshold"] == 0.4


@pytest.mark.parametrize(
    "y,scores,expected_ks",
    [
        ([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.8], 0.5),
        ([0, 1, 0, 1, 0, 1], [0.1, 0.2, 0.4, 0.4, 0.6, 0.8], 1 / 3),
    ],
)
def test_ks_ties_choose_highest_threshold(y, scores, expected_ks):
    """Include a mathematical tie obscured by floating-point subtraction."""
    metrics, _, _ = compute_discrimination(y, scores)
    assert metrics["ks"] == pytest.approx(expected_ks)
    assert metrics["ks_threshold"] == 0.8


def test_manual_classification(small_sample):
    y, scores = small_sample
    result = classification_diagnostics(y, scores, 0.2)
    assert result == pytest.approx(
        {
            "cutoff": 0.2,
            "tn": 1,
            "fp": 2,
            "fn": 0,
            "tp": 3,
            "precision": 3 / 5,
            "recall": 1,
            "specificity": 1 / 3,
            "f1": 3 / 4,
            "balanced_accuracy": 2 / 3,
        }
    )


@pytest.mark.parametrize(
    "cutoff,counts,precision,recall",
    [
        (0, (0, 3, 0, 3), 0.5, 1),
        (1, (3, 0, 3, 0), 0, 0),
    ],
)
def test_classification_boundary_cutoffs(
    small_sample, cutoff, counts, precision, recall
):
    y, scores = small_sample
    result = classification_diagnostics(y, scores, cutoff)
    assert tuple(result[key] for key in ("tn", "fp", "fn", "tp")) == counts
    assert result["precision"] == precision
    assert result["recall"] == recall
    assert result["balanced_accuracy"] == 0.5
    if cutoff == 1:
        assert result["f1"] == 0


def test_threshold_table(small_sample):
    y, scores = small_sample
    table = threshold_diagnostics(y, scores)
    np.testing.assert_array_equal(table["PD cutoff"], [0.1, 0.2, 0.3, 0.5, 0.8])
    np.testing.assert_array_equal(
        table[["TP", "FP", "FN", "TN"]],
        [[3, 3, 0, 0], [3, 2, 0, 1], [2, 1, 1, 2], [2, 0, 1, 3], [1, 0, 2, 3]],
    )
    np.testing.assert_allclose(table["TPR - FPR"], [0, 1 / 3, 1 / 3, 2 / 3, 1 / 3])
    for _, row in table.iterrows():
        result = classification_diagnostics(y, scores, row["PD cutoff"])
        assert row["Precision"] == pytest.approx(result["precision"])
        assert row["Recall (TPR)"] == pytest.approx(result["recall"])
        assert row["FPR"] == pytest.approx(1 - result["specificity"])


def test_bootstrap_reproducibility_and_stratification(small_sample, monkeypatch):
    y, scores = small_sample
    # Observe the actual inputs to AUC without replacing its calculation.
    calls = []

    def checked_auc(sample_y, sample_scores):
        assert len(sample_y) == len(y)
        assert np.count_nonzero(sample_y == 1) == 3
        assert np.count_nonzero(sample_y == 0) == 3
        assert set(zip(sample_y, sample_scores)) <= set(zip(y, scores))
        calls.append(tuple(zip(sample_y, sample_scores)))
        return roc_auc_score(sample_y, sample_scores)

    monkeypatch.setattr(discrimination, "roc_auc_score", checked_auc)
    first = bootstrap_auc_ci(y, scores, n_resamples=60, seed=7)
    assert len(calls) == 60
    first_samples = calls.copy()
    calls.clear()
    second = bootstrap_auc_ci(y, scores, n_resamples=60, seed=7)
    assert first == second
    assert calls == first_samples
    assert len(set(calls)) > 1
    assert 0 <= first[0] <= first[1] <= 1
    # Recalculate every bootstrap AUC by pairwise comparisons, including ties.
    manual_aucs = []
    for sample in first_samples:
        positives = [score for outcome, score in sample if outcome == 1]
        negatives = [score for outcome, score in sample if outcome == 0]
        wins = sum(
            1.0 if positive > negative else 0.5 if positive == negative else 0.0
            for positive in positives
            for negative in negatives
        )
        manual_aucs.append(wins / (len(positives) * len(negatives)))
    np.testing.assert_allclose(first, np.quantile(manual_aucs, [0.025, 0.975]))
    # At least one draw contains a repeated pair not available twice originally.
    assert any(len(set(sample)) < len(sample) for sample in calls)


@pytest.mark.parametrize(
    "scores,expected", [([0.1, 0.9], 1), ([0.9, 0.1], 0), ([0.4, 0.4], 0.5)]
)
def test_bootstrap_known_degenerate_intervals(scores, expected):
    assert bootstrap_auc_ci([0, 1], scores, n_resamples=10) == (expected, expected)


def test_input_immutability(small_sample):
    y, scores = small_sample
    original_y, original_scores = y.copy(), scores.copy()
    compute_discrimination(y, scores)
    bootstrap_auc_ci(y, scores, n_resamples=5)
    classification_diagnostics(y, scores, 0.5)
    threshold_diagnostics(y, scores)
    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(scores, original_scores)


def _classification_at_half(y, scores):
    return classification_diagnostics(y, scores, 0.5)


@pytest.mark.parametrize(
    "function",
    [
        compute_discrimination,
        bootstrap_auc_ci,
        _classification_at_half,
        threshold_diagnostics,
    ],
)
@pytest.mark.parametrize(
    "y,scores",
    [
        ([], []),
        ([0, 1], [0.2]),
        ([[0, 1]], [[0.2, 0.3]]),
        ([0, 0], [0.2, 0.3]),
        ([1, 1], [0.2, 0.3]),
        ([0, 2], [0.2, 0.3]),
        ([0, np.nan], [0.2, 0.3]),
        (["0", "1"], [0.2, 0.3]),
        ([0, 1], [0, 0.3]),
        ([0, 1], [0.2, 1]),
        ([0, 1], [-0.1, 0.3]),
        ([0, 1], [0.2, 1.1]),
        ([0, 1], [0.2, np.nan]),
        ([0, 1], [0.2, np.inf]),
        ([0, 1], [".2", ".3"]),
        ([0, 1], [False, True]),
    ],
)
def test_rejects_invalid_inputs(function, y, scores):
    with pytest.raises(ValueError):
        function(y, scores)


@pytest.mark.parametrize("cutoff", [-0.1, 1.1, np.inf, np.nan, True, ".5"])
def test_rejects_invalid_cutoffs(small_sample, cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        classification_diagnostics(*small_sample, cutoff)


@pytest.mark.parametrize("n_resamples", [0, 1, -2, 2.5, True, "10"])
def test_rejects_invalid_resample_count(small_sample, n_resamples):
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_auc_ci(*small_sample, n_resamples=n_resamples)


@pytest.mark.parametrize("seed", [-1, 1.5, True, "7", None])
def test_rejects_invalid_seed(small_sample, seed):
    with pytest.raises(ValueError, match="seed"):
        bootstrap_auc_ci(*small_sample, seed=seed)


def _primary(scenario):
    panel = load_panel(DATA_DIR / f"synthetic_{scenario}.csv")
    _, early_ids = analyze_panel_mechanics(panel)
    return select_primary_cohort(panel, early_ids)


@pytest.mark.parametrize(
    "scenario,expected,cutoff,rating,ci,counts",
    [
        (
            "baseline",
            (0.837341, 0.674683, 0.543071, 0.176375),
            0.038,
            4,
            (0.817326, 0.856587),
            (6636, 2770, 64, 330),
        ),
        (
            "miscalibrated",
            (0.837341, 0.674683, 0.543071, 0.176375),
            0.003733,
            4,
            (0.817326, 0.856587),
            (6636, 2770, 64, 330),
        ),
        (
            "drift",
            (0.827748, 0.655497, 0.549135, 0.193015),
            0.067537,
            5,
            (0.808275, 0.848471),
            (7340, 1996, 110, 354),
        ),
    ],
)
def test_synthetic_discrimination(
    synthetic_data, scenario, expected, cutoff, rating, ci, counts
):
    primary = _primary(scenario)
    y, scores = primary["observed_default_12m"].to_numpy(), primary["pd_12m"].to_numpy()
    metrics, _, pr = compute_discrimination(y, scores)
    np.testing.assert_allclose(
        [metrics[key] for key in ("auc", "gini", "ks", "average_precision")],
        expected,
        atol=1e-6,
        rtol=0,
    )
    assert metrics["ks_threshold"] == pytest.approx(cutoff, abs=1e-12, rel=0)
    assert set(primary.loc[primary["pd_12m"].eq(cutoff), "rating_grade"]) == {rating}
    interval = bootstrap_auc_ci(y, scores)
    np.testing.assert_allclose(interval, ci, atol=1e-6, rtol=0)
    # A regression property of these samples, not a universal CI guarantee.
    assert interval[0] <= metrics["auc"] <= interval[1]
    diagnostics = classification_diagnostics(y, scores, metrics["ks_threshold"])
    assert tuple(diagnostics[key] for key in ("tn", "fp", "fn", "tp")) == counts
    assert len(threshold_diagnostics(y, scores)) == 10
    assert pr["threshold"].eq(cutoff).sum() == 1


def test_synthetic_monotonic_transformation_invariance(synthetic_data):
    baseline, miscalibrated = _primary("baseline"), _primary("miscalibrated")
    pd.testing.assert_frame_equal(
        baseline.drop(columns="pd_12m"), miscalibrated.drop(columns="pd_12m")
    )
    y = baseline["observed_default_12m"].to_numpy()
    a, roc_a, pr_a = compute_discrimination(y, baseline["pd_12m"])
    b, roc_b, pr_b = compute_discrimination(y, miscalibrated["pd_12m"])
    for key in ("auc", "gini", "ks", "average_precision"):
        assert a[key] == b[key]
    assert a["ks_threshold"] != b["ks_threshold"]
    pd.testing.assert_frame_equal(
        roc_a.drop(columns="threshold"), roc_b.drop(columns="threshold")
    )
    pd.testing.assert_frame_equal(
        pr_a.drop(columns="threshold"), pr_b.drop(columns="threshold")
    )
