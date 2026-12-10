"""Evaluate calibration of borrower-level default probability forecasts."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import binomtest, norm, spearmanr
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def _validate_inputs(y_true, predicted_pd) -> tuple[np.ndarray, np.ndarray]:
    """Return binary outcomes and finite, strictly interior probabilities."""
    y = np.asarray(y_true)
    scores = np.asarray(predicted_pd)
    if y.ndim != 1 or scores.ndim != 1 or y.size != scores.size or y.size == 0:
        raise ValueError(
            "Outcomes and PDs must be nonempty 1-D arrays of equal length."
        )
    if y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
        raise ValueError("Outcomes must contain only binary values (0 and 1).")
    if scores.dtype.kind not in "iuf":
        raise ValueError("PDs must contain real numeric values.")
    scores = scores.astype(float, copy=False)
    if not np.isfinite(scores).all() or not ((scores > 0) & (scores < 1)).all():
        raise ValueError("PDs must be finite and strictly between zero and one.")
    return y.astype(int, copy=False), scores


def compute_portfolio_calibration(y_true, predicted_pd) -> dict:
    """Return aggregate calibration diagnostics for a single borrower cohort.

    Wilson bounds are descriptive binomial approximations. The two-sided
    normal Z-test assumes independent Bernoulli outcomes with individual PDs
    under the calibration null; it is not an exact Poisson-binomial test.
    """
    y, scores = _validate_inputs(y_true, predicted_pd)
    n_borrowers = len(y)
    observed_defaults = int(y.sum())
    expected_defaults = float(scores.sum())
    observed_default_rate = observed_defaults / n_borrowers
    mean_predicted_pd = expected_defaults / n_borrowers
    absolute_gap_pp = 100 * (observed_default_rate - mean_predicted_pd)
    wilson = binomtest(observed_defaults, n_borrowers).proportion_ci(
        confidence_level=0.95, method="wilson"
    )
    variance_under_calibration = float((scores * (1 - scores)).sum())
    z_calibration = (observed_defaults - expected_defaults) / np.sqrt(
        variance_under_calibration
    )
    return {
        "borrowers": n_borrowers,
        "observed_defaults": observed_defaults,
        "expected_defaults": expected_defaults,
        "observed_default_rate": observed_default_rate,
        "mean_predicted_pd": mean_predicted_pd,
        "gap_percentage_points": absolute_gap_pp,
        "oe_ratio": observed_defaults / expected_defaults,
        "wilson_ci_lower": float(wilson.low),
        "wilson_ci_upper": float(wilson.high),
        "z_statistic": float(z_calibration),
        "p_value": float(2 * norm.sf(abs(z_calibration))),
    }


def early_exit_sensitivity(primary: pd.DataFrame) -> pd.DataFrame:
    """Compare the primary cohort with and without flagged early exits.

    Excluding early exits is a sensitivity analysis, not a cleaning step.
    AUC is NaN if either sample contains only one outcome class.
    """
    _validate_inputs(primary["observed_default_12m"], primary["pd_12m"])
    flags = primary["early_exit_future_default"]
    if not pd.api.types.is_bool_dtype(flags) or flags.isna().any():
        raise ValueError("Early-exit flags must be nonmissing boolean values.")
    restricted = primary.loc[~flags]
    if restricted.empty:
        raise ValueError("Excluding early exits leaves an empty cohort.")

    rows = []
    for name, sample in (
        ("Primary cohort", primary),
        ("Excluding early exits", restricted),
    ):
        y = sample["observed_default_12m"].to_numpy()
        scores = sample["pd_12m"].to_numpy()
        rows.append(
            {
                "Sample": name,
                "Borrowers": len(sample),
                "Observed default rate": float(y.mean()),
                "Mean PD": float(scores.mean()),
                "O/E": float(y.sum() / scores.sum()),
                "ROC AUC": (
                    float(roc_auc_score(y, scores))
                    if np.unique(y).size == 2
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _rating_summary(primary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a validated cohort with one common PD per rating."""
    y, scores = _validate_inputs(primary["observed_default_12m"], primary["pd_12m"])
    ratings = np.asarray(primary["rating_grade"])
    if (
        ratings.dtype.kind not in "iuf"
        or not np.isfinite(ratings).all()
        or not ((ratings > 0) & (ratings % 1 == 0)).all()
    ):
        raise ValueError("Ratings must contain positive integers.")
    data = pd.DataFrame(
        {"rating_grade": ratings, "observed_default_12m": y, "pd_12m": scores}
    )
    if not data.groupby("rating_grade")["pd_12m"].nunique().eq(1).all():
        raise ValueError("Rating-level binomial tests require a common PD per rating.")
    return (
        data.groupby("rating_grade", as_index=False)
        .agg(
            customers=("observed_default_12m", "size"),
            defaults=("observed_default_12m", "sum"),
            predicted_pd=("pd_12m", "mean"),
        )
        .sort_values("rating_grade")
        .reset_index(drop=True)
    )


def compute_rating_calibration(primary: pd.DataFrame) -> pd.DataFrame:
    """Return observed and expected default rates and Wilson CIs by rating."""
    bucket = _rating_summary(primary)
    bucket["observed_rate"] = bucket["defaults"] / bucket["customers"]
    bucket["expected_defaults"] = bucket["customers"] * bucket["predicted_pd"]
    bucket["gap_percentage_points"] = 100 * (
        bucket["observed_rate"] - bucket["predicted_pd"]
    )
    bucket["observed_expected_ratio"] = bucket["defaults"] / bucket["expected_defaults"]
    confidence_bounds = [
        binomtest(int(row.defaults), int(row.customers)).proportion_ci(
            confidence_level=0.95, method="wilson"
        )
        for row in bucket.itertuples(index=False)
    ]
    bucket["ci_lower"] = [bounds.low for bounds in confidence_bounds]
    bucket["ci_upper"] = [bounds.high for bounds in confidence_bounds]
    return bucket


def rating_binomial_tests(
    primary: pd.DataFrame, alternative: str = "greater", alpha: float = 0.05
) -> pd.DataFrame:
    """Perform exact binomial tests with Bonferroni correction across ratings.

    The default alternative tests underprediction of risk. Use 'less' for
    overprediction or 'two-sided' for departures in either direction.
    Tests assume independent borrowers with a common forecast PD per grade.
    """
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'.")
    if (
        isinstance(alpha, (bool, np.bool_))
        or not isinstance(alpha, (int, float, np.integer, np.floating))
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be strictly between zero and one.")
    bucket_tests = _rating_summary(primary)
    bucket_tests["binomial_p"] = [
        binomtest(
            int(row.defaults),
            int(row.customers),
            float(row.predicted_pd),
            alternative=alternative,
        ).pvalue
        for row in bucket_tests.itertuples(index=False)
    ]
    bucket_tests["bonferroni_p"] = np.minimum(
        1.0, bucket_tests["binomial_p"] * len(bucket_tests)
    )
    bucket_tests["significant_after_adjustment"] = bucket_tests["bonferroni_p"] < alpha
    bucket_tests["alternative"] = alternative
    return bucket_tests


def _fit_calibration(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Fit an unpenalized logistic intercept and slope on logit PDs."""
    if np.unique(y).size != 2:
        raise ValueError("Logistic calibration requires both outcome classes.")
    if np.ptp(x) == 0:
        raise ValueError("Logistic calibration requires nonconstant PDs.")
    nondefaults, defaults = x[y == 0], x[y == 1]
    if nondefaults.max() <= defaults.min() or defaults.max() <= nondefaults.min():
        raise ValueError(
            "Logistic calibration is not estimable under class separation."
        )

    def objective(parameters):
        eta = parameters[0] + parameters[1] * x
        loss = np.logaddexp(0, eta).sum() - np.dot(y, eta)
        residual = expit(eta) - y
        gradient = np.array([residual.sum(), np.dot(residual, x)])
        return loss, gradient

    result = minimize(objective, x0=np.array([0.0, 1.0]), method="L-BFGS-B", jac=True)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Calibration fit did not converge: {result.message}")
    return result.x


def fit_logistic_calibration(y_true, predicted_pd) -> dict:
    """Estimate calibration intercept, slope and a separate intercept-only shift.

    The unpenalized joint model is diagnostic and in-sample. The odds
    multiplier holds the slope at one and matches total observed defaults.
    """
    y, scores = _validate_inputs(y_true, predicted_pd)
    x = logit(scores)
    intercept, slope = _fit_calibration(y, x)

    def objective(shift):
        return expit(shift + x).sum() - y.sum()

    # Retain the original bracket when possible; extend it when necessary.
    target_logit = logit(y.mean())
    low = min(-15.0, target_logit - x.max() - 1.0)
    high = max(15.0, target_logit - x.min() + 1.0)
    level_shift = brentq(objective, low, high)
    if level_shift > np.log(np.finfo(float).max):
        raise ValueError("The fitted odds multiplier exceeds floating-point range.")
    return {
        "intercept": float(intercept),
        "slope": float(slope),
        "level_shift": float(level_shift),
        "odds_multiplier": float(np.exp(level_shift)),
    }


def bootstrap_slope_ci(
    y_true, predicted_pd, n_resamples: int = 500, seed: int = 2026
) -> tuple[float, float]:
    """Return the ordinary borrower-bootstrap 95% percentile slope interval.

    Unlike the stratified AUC bootstrap, class counts can vary. Fail explicitly
    if a replicate has no finite identifiable fit; do not silently discard it.
    Independent borrower observations are assumed.
    """
    y, scores = _validate_inputs(y_true, predicted_pd)
    if (
        isinstance(n_resamples, (bool, np.bool_))
        or not isinstance(n_resamples, (int, np.integer))
        or n_resamples < 2
    ):
        raise ValueError("n_resamples must be an integer of at least two.")
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer.")
    x = logit(scores)
    _fit_calibration(y, x)
    rng = np.random.default_rng(seed)
    bootstrap_slopes = np.empty(n_resamples)
    for iteration in range(n_resamples):
        indices = rng.integers(0, len(y), len(y))
        try:
            bootstrap_slopes[iteration] = _fit_calibration(y[indices], x[indices])[1]
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Calibration bootstrap replicate {iteration + 1} failed: {exc}"
            ) from exc
    low, high = np.quantile(bootstrap_slopes, [0.025, 0.975])
    return float(low), float(high)


def rating_rank_correlation(primary: pd.DataFrame) -> float:
    """Return unweighted Spearman correlation of rating and observed rate.

    Return NaN if fewer than two ratings or constant observed rates make the
    correlation undefined. This is a descriptive rating-order diagnostic.
    """
    bucket = _rating_summary(primary)
    observed_rate = bucket["defaults"] / bucket["customers"]
    if len(bucket) < 2 or observed_rate.nunique() < 2:
        return float("nan")
    return float(spearmanr(bucket["rating_grade"], observed_rate).statistic)


def compute_probability_scores(y_true, predicted_pd) -> pd.DataFrame:
    """Compare Brier and log loss against an in-sample prevalence benchmark."""
    y, scores = _validate_inputs(y_true, predicted_pd)
    constant_forecast = np.full_like(scores, y.mean(), dtype=float)
    return pd.DataFrame(
        {
            "Score": ["Brier score", "Log loss"],
            "Model PDs": [
                brier_score_loss(y, scores),
                log_loss(y, scores, labels=[0, 1]),
            ],
            "Constant prevalence benchmark": [
                brier_score_loss(y, constant_forecast),
                log_loss(y, constant_forecast, labels=[0, 1]),
            ],
        }
    )
