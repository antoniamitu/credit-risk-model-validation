"""Unit and synthetic-scenario integration tests for PD calibration."""

from math import erfc, log, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import root
from scipy.special import expit, logit

from src import calibration
from src.calibration import (
    bootstrap_slope_ci,
    compute_portfolio_calibration,
    compute_probability_scores,
    compute_rating_calibration,
    early_exit_sensitivity,
    fit_logistic_calibration,
    rating_binomial_tests,
    rating_rank_correlation,
)
from src.data_validation import (
    analyze_panel_mechanics,
    load_panel,
    select_primary_cohort,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def small_cohort():
    return pd.DataFrame(
        {
            "rating_grade": [1, 1, 2, 2],
            "observed_default_12m": [0, 0, 0, 1],
            "pd_12m": [0.1, 0.1, 0.3, 0.3],
            "early_exit_future_default": [False, False, False, True],
        }
    )


def _wilson(k, n):
    """Independent closed-form Wilson interval at the 95% level."""
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half_width = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0, center - half_width), min(1, center + half_width)


def test_portfolio_manual_calculation(small_cohort):
    result = compute_portfolio_calibration(
        small_cohort.observed_default_12m, small_cohort.pd_12m
    )
    # O=1, E=.8, variance=2*.1*.9 + 2*.3*.7=.6.
    z = 0.2 / sqrt(0.6)
    expected = {
        "borrowers": 4,
        "observed_defaults": 1,
        "expected_defaults": 0.8,
        "observed_default_rate": 0.25,
        "mean_predicted_pd": 0.2,
        "gap_percentage_points": 5,
        "oe_ratio": 1.25,
        "wilson_ci_lower": _wilson(1, 4)[0],
        "wilson_ci_upper": _wilson(1, 4)[1],
        "z_statistic": z,
        "p_value": erfc(abs(z) / sqrt(2)),
    }
    assert result == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("outcome", [0, 1])
def test_single_class_descriptive_metrics(outcome):
    y, scores = [outcome, outcome], [0.2, 0.3]
    result = compute_portfolio_calibration(y, scores)
    assert result["observed_default_rate"] == outcome
    assert result["oe_ratio"] == pytest.approx(4 * outcome)
    np.testing.assert_allclose(
        [result["wilson_ci_lower"], result["wilson_ci_upper"]],
        _wilson(2 * outcome, 2),
        atol=1e-12,
    )
    losses = compute_probability_scores(y, scores)
    assert losses["Constant prevalence benchmark"].to_numpy() == pytest.approx(
        [0, 0], abs=1e-12
    )
    assert np.isfinite(losses["Model PDs"]).all()


def test_rating_calibration_manual(small_cohort):
    result = compute_rating_calibration(small_cohort)
    assert result.rating_grade.tolist() == [1, 2]
    assert result.customers.tolist() == [2, 2]
    assert result.defaults.tolist() == [0, 1]
    for key, expected in {
        "predicted_pd": [0.1, 0.3],
        "observed_rate": [0, 0.5],
        "expected_defaults": [0.2, 0.6],
        "gap_percentage_points": [-10, 20],
        "observed_expected_ratio": [0, 5 / 3],
    }.items():
        np.testing.assert_allclose(result[key], expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        result[["ci_lower", "ci_upper"]], [_wilson(0, 2), _wilson(1, 2)], atol=1e-12
    )


@pytest.mark.parametrize(
    "alternative,expected",
    [
        ("greater", [1.0, 0.51]),
        ("less", [0.81, 0.91]),
        ("two-sided", [1.0, 0.51]),
    ],
)
def test_exact_binomial_probabilities(small_cohort, alternative, expected):
    # Grade 1: P(K=0,1,2)=(.81,.18,.01). Grade 2: (.49,.42,.09).
    tests = rating_binomial_tests(small_cohort, alternative=alternative)
    np.testing.assert_allclose(tests.binomial_p, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        tests.bonferroni_p, np.minimum(1, 2 * np.array(expected))
    )
    assert not tests.significant_after_adjustment.any()
    assert tests.alternative.tolist() == [alternative] * 2


def test_binomial_direction_and_significance():
    primary = pd.DataFrame(
        {
            "rating_grade": np.repeat([1, 2], 10),
            "observed_default_12m": np.repeat([0, 1], 10),
            "pd_12m": 0.5,
        }
    )
    for alternative, expected in [
        ("greater", [False, True]),
        ("less", [True, False]),
        ("two-sided", [True, True]),
    ]:
        result = rating_binomial_tests(primary, alternative=alternative)
        assert result.significant_after_adjustment.tolist() == expected
        small_p = (2 if alternative == "two-sided" else 1) / 2**10
        assert min(result.binomial_p) == pytest.approx(small_p)
        assert min(result.bonferroni_p) == pytest.approx(2 * small_p)
    pd.testing.assert_frame_equal(
        rating_binomial_tests(primary),
        rating_binomial_tests(primary, alternative="greater"),
    )
    assert not rating_binomial_tests(
        primary, alpha=0.001
    ).significant_after_adjustment.any()


def test_early_exit_sensitivity_manual(small_cohort):
    result = early_exit_sensitivity(small_cohort)
    assert result.Borrowers.tolist() == [4, 3]
    np.testing.assert_allclose(result["Observed default rate"], [0.25, 0])
    np.testing.assert_allclose(result["Mean PD"], [0.2, 0.5 / 3])
    np.testing.assert_allclose(result["O/E"], [1.25, 0])
    assert result["ROC AUC"].iloc[0] == pytest.approx(5 / 6)
    assert np.isnan(result["ROC AUC"].iloc[1])


@pytest.mark.parametrize(
    "flags", [[True] * 4, [0, 0, 0, 1], [False, False, False, None]]
)
def test_invalid_early_exit_flags(small_cohort, flags):
    small_cohort["early_exit_future_default"] = flags
    with pytest.raises(ValueError):
        early_exit_sensitivity(small_cohort)


def test_probability_scores_manual(small_cohort):
    scores = compute_probability_scores(
        small_cohort.observed_default_12m, small_cohort.pd_12m
    )
    assert scores.Score.tolist() == ["Brier score", "Log loss"]
    expected_brier = (0.1**2 + 0.1**2 + 0.3**2 + 0.7**2) / 4
    expected_log = -(2 * log(0.9) + log(0.7) + log(0.3)) / 4
    benchmark_brier = 0.25 * 0.75
    benchmark_log = -(3 * log(0.75) + log(0.25)) / 4
    np.testing.assert_allclose(
        scores["Model PDs"], [expected_brier, expected_log], atol=1e-12
    )
    np.testing.assert_allclose(
        scores["Constant prevalence benchmark"],
        [benchmark_brier, benchmark_log],
        atol=1e-12,
    )


@pytest.fixture
def logistic_sample():
    # Invert logit(rate)=.4+.65*logit(PD) for an exact finite MLE.
    rates = np.array([0.2, 0.5, 0.8])
    y = np.concatenate([np.r_[np.ones(k), np.zeros(10 - k)] for k in (2, 5, 8)])
    scores = np.repeat(expit((logit(rates) - 0.4) / 0.65), 10)
    return y, scores


def test_logistic_known_coefficients_and_odds_shift(logistic_sample):
    y, scores = logistic_sample
    result = fit_logistic_calibration(y, scores)
    assert result["intercept"] == pytest.approx(0.4, abs=1e-5)
    assert result["slope"] == pytest.approx(0.65, abs=1e-5)
    # Symmetric empirical rates and a symmetric logit grid after the shift.
    assert result["level_shift"] == pytest.approx(0.4 / 0.65, abs=1e-10)
    assert result["odds_multiplier"] == pytest.approx(np.exp(result["level_shift"]))
    assert expit(logit(scores) + result["level_shift"]).sum() == pytest.approx(
        y.sum(), abs=1e-10
    )


def test_odds_shift_can_exceed_original_bracket(logistic_sample):
    y, _ = logistic_sample
    scores = np.repeat(expit([-30.0, -29.0, -28.0]), 10)
    result = fit_logistic_calibration(y, scores)
    assert result["level_shift"] == pytest.approx(29.0, abs=1e-8)
    assert expit(logit(scores) + result["level_shift"]).sum() == pytest.approx(
        y.sum(), abs=1e-8
    )


@pytest.mark.parametrize("function", [fit_logistic_calibration, bootstrap_slope_ci])
@pytest.mark.parametrize(
    "y,scores",
    [
        ([0, 0], [0.2, 0.3]),
        ([1, 1], [0.2, 0.3]),
        ([0, 1], [0.3, 0.3]),
        ([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]),
        ([1, 1, 0, 0], [0.1, 0.2, 0.3, 0.4]),
        ([0, 0, 1, 1], [0.1, 0.2, 0.2, 0.4]),
    ],
)
def test_nonestimable_logistic_calibration(function, y, scores):
    with pytest.raises(ValueError):
        function(y, scores)


def test_ordinary_bootstrap_against_independent_score_equations(logistic_sample):
    y, scores = (np.tile(a, 4) for a in logistic_sample)
    seed, count = 8, 30
    interval = bootstrap_slope_ci(y, scores, n_resamples=count, seed=seed)
    assert interval == bootstrap_slope_ci(y, scores, n_resamples=count, seed=seed)
    x = logit(scores)
    rng = np.random.default_rng(seed)
    slopes, class_counts = [], []
    for _ in range(count):
        indices = rng.integers(0, len(y), len(y))
        yy, xx = y[indices], x[indices]
        class_counts.append(yy.sum())

        # Independently solve the likelihood score equations, rather than
        # reusing the production L-BFGS-B fit or stratifying on outcomes.
        def equations(parameters):
            residual = expit(parameters[0] + parameters[1] * xx) - yy
            return [residual.sum(), residual @ xx]

        fitted = root(equations, [0.4, 0.65])
        assert fitted.success
        np.testing.assert_allclose(equations(fitted.x), 0, atol=1e-7)
        slopes.append(fitted.x[1])
    assert len(set(class_counts)) > 1
    np.testing.assert_allclose(
        interval, np.quantile(slopes, [0.025, 0.975]), atol=2e-5, rtol=0
    )


def test_bootstrap_fails_on_degenerate_replicate():
    # The full sample is estimable, but a small ordinary bootstrap can separate.
    with pytest.raises(ValueError, match="bootstrap replicate"):
        bootstrap_slope_ci([0, 1, 0, 1], [0.2, 0.2, 0.7, 0.7], n_resamples=30, seed=0)


@pytest.mark.parametrize("n_resamples", [0, 1, -2, 2.5, True, "10"])
def test_invalid_resample_count(logistic_sample, n_resamples):
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_slope_ci(*logistic_sample, n_resamples=n_resamples)


@pytest.mark.parametrize("seed", [-1, 1.5, True, "7", None])
def test_invalid_seed(logistic_sample, seed):
    with pytest.raises(ValueError, match="seed"):
        bootstrap_slope_ci(*logistic_sample, seed=seed)


@pytest.mark.parametrize(
    "outcomes,expected", [([0, 0, 0, 1], 1), ([0, 1, 0, 0], -1), ([0, 1, 0, 1], np.nan)]
)
def test_spearman(small_cohort, outcomes, expected):
    small_cohort["observed_default_12m"] = outcomes
    result = rating_rank_correlation(small_cohort)
    if np.isnan(expected):
        assert np.isnan(result)
    else:
        assert result == pytest.approx(expected)


def test_spearman_single_grade(small_cohort):
    assert np.isnan(rating_rank_correlation(small_cohort.iloc[:2]))


@pytest.mark.parametrize(
    "function",
    [
        compute_portfolio_calibration,
        compute_probability_scores,
        fit_logistic_calibration,
        bootstrap_slope_ci,
    ],
)
@pytest.mark.parametrize(
    "y,scores",
    [
        ([], []),
        ([0, 1], [0.2]),
        ([[0, 1]], [[0.2, 0.3]]),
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
def test_invalid_array_inputs(function, y, scores):
    with pytest.raises(ValueError):
        function(y, scores)


@pytest.mark.parametrize(
    "function",
    [compute_rating_calibration, rating_binomial_tests, rating_rank_correlation],
)
@pytest.mark.parametrize(
    "ratings,pds",
    [
        ([0, 0, 2, 2], [0.1, 0.1, 0.3, 0.3]),
        ([1.5, 1.5, 2, 2], [0.1, 0.1, 0.3, 0.3]),
        ([1, 1, 2, np.nan], [0.1, 0.1, 0.3, 0.3]),
        (["1", "1", "2", "2"], [0.1, 0.1, 0.3, 0.3]),
        ([1, 1, 2, 2], [0.1, 0.2, 0.3, 0.3]),
    ],
)
def test_invalid_rating_inputs(small_cohort, function, ratings, pds):
    small_cohort["rating_grade"] = ratings
    small_cohort["pd_12m"] = pds
    with pytest.raises(ValueError):
        function(small_cohort)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, np.nan, np.inf, True, ".05"])
def test_invalid_alpha(small_cohort, alpha):
    with pytest.raises(ValueError, match="alpha"):
        rating_binomial_tests(small_cohort, alpha=alpha)


def test_invalid_alternative(small_cohort):
    with pytest.raises(ValueError, match="alternative"):
        rating_binomial_tests(small_cohort, alternative="invalid")


def test_failed_optimizer_is_reported(logistic_sample, monkeypatch):
    monkeypatch.setattr(
        calibration,
        "minimize",
        lambda *a, **k: SimpleNamespace(success=False, message="test failure"),
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        fit_logistic_calibration(*logistic_sample)


def test_input_immutability(small_cohort, logistic_sample):
    original = small_cohort.copy(deep=True)
    compute_portfolio_calibration(
        small_cohort.observed_default_12m, small_cohort.pd_12m
    )
    compute_probability_scores(small_cohort.observed_default_12m, small_cohort.pd_12m)
    early_exit_sensitivity(small_cohort)
    compute_rating_calibration(small_cohort)
    rating_binomial_tests(small_cohort)
    rating_rank_correlation(small_cohort)
    pd.testing.assert_frame_equal(small_cohort, original)
    y, scores = (np.tile(a, 4) for a in logistic_sample)
    original_y, original_scores = y.copy(), scores.copy()
    fit_logistic_calibration(y, scores)
    bootstrap_slope_ci(y, scores, n_resamples=5, seed=8)
    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(scores, original_scores)


@pytest.mark.parametrize(
    "scenario,expected",
    [
        (
            "baseline",
            (
                394,
                405.9,
                0.970682,
                -0.637476,
                0.5238148,
                -0.118374,
                0.964282,
                (0.890279, 1.045209),
                0.966003,
                0,
                19,
                0.929956,
                0.034910,
                0.135329,
            ),
        ),
        (
            "miscalibrated",
            (
                394,
                92.07975,
                4.278900,
                32.576217,
                8.908823e-233,
                0.267289,
                0.626765,
                (0.578541, 0.679364),
                5.420571,
                10,
                19,
                4.107384,
                0.037379,
                0.173678,
            ),
        ),
        (
            "drift",
            (
                464,
                456.0214,
                1.017496,
                0.403972,
                0.6862330,
                -0.002544,
                0.990093,
                (0.915037, 1.075730),
                1.020510,
                0,
                23,
                0.974792,
                0.040526,
                0.153949,
            ),
        ),
    ],
)
def test_synthetic_calibration(synthetic_data, scenario, expected):
    (
        observed,
        expected_defaults,
        oe,
        z,
        p_value,
        intercept,
        slope,
        ci,
        odds,
        rejected,
        exits,
        restricted_oe,
        brier,
        logloss,
    ) = expected
    panel = load_panel(DATA_DIR / f"synthetic_{scenario}.csv")
    _, early_ids = analyze_panel_mechanics(panel)
    primary = select_primary_cohort(panel, early_ids)
    y, scores = primary.observed_default_12m.to_numpy(), primary.pd_12m.to_numpy()
    portfolio = compute_portfolio_calibration(y, scores)
    assert portfolio["borrowers"] == 9800
    assert portfolio["observed_defaults"] == observed
    assert portfolio["expected_defaults"] == pytest.approx(
        expected_defaults, abs=1e-8, rel=0
    )
    assert portfolio["oe_ratio"] == pytest.approx(oe, abs=1e-6, rel=0)
    assert portfolio["z_statistic"] == pytest.approx(z, abs=1e-6, rel=0)
    # Relative tolerance matters for the extremely small miscalibration p-value.
    assert portfolio["p_value"] == pytest.approx(p_value, rel=2e-5, abs=0)
    rating = compute_rating_calibration(primary)
    assert len(rating) == 10
    assert rating.customers.sum() == len(primary)
    assert rating.defaults.sum() == observed
    assert rating.expected_defaults.sum() == pytest.approx(
        expected_defaults, abs=1e-8, rel=0
    )
    tests = rating_binomial_tests(primary)
    assert tests.significant_after_adjustment.sum() == rejected
    assert rating_rank_correlation(primary) == pytest.approx(1)
    fit = fit_logistic_calibration(y, scores)
    assert fit["intercept"] == pytest.approx(intercept, abs=1e-4, rel=0)
    assert fit["slope"] == pytest.approx(slope, abs=1e-4, rel=0)
    assert fit["odds_multiplier"] == pytest.approx(odds, abs=1e-5, rel=0)
    np.testing.assert_allclose(bootstrap_slope_ci(y, scores), ci, atol=1e-4, rtol=0)
    sensitivity = early_exit_sensitivity(primary)
    assert sensitivity.Borrowers.tolist() == [9800, 9800 - exits]
    assert sensitivity["O/E"].iloc[1] == pytest.approx(restricted_oe, abs=1e-6, rel=0)
    losses = compute_probability_scores(y, scores)
    np.testing.assert_allclose(losses["Model PDs"], [brier, logloss], atol=1e-6, rtol=0)
    if scenario == "miscalibrated":
        assert (
            losses["Model PDs"].iloc[0]
            < losses["Constant prevalence benchmark"].iloc[0]
        )
        assert (
            losses["Model PDs"].iloc[1]
            > losses["Constant prevalence benchmark"].iloc[1]
        )
    else:
        assert (losses["Model PDs"] < losses["Constant prevalence benchmark"]).all()
    # Ground truth is read only after validation results have been computed.
    truth = pd.read_csv(DATA_DIR / "synthetic_truth.csv")
    truth = truth.loc[truth.scenario.eq(scenario)].set_index("rating_grade")
    np.testing.assert_allclose(
        rating.predicted_pd, rating.rating_grade.map(truth.model_pd), atol=1e-12, rtol=0
    )
