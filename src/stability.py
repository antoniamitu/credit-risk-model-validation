"""Describe temporal performance, rating stability and survivor migrations."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data_validation import HORIZON_MONTHS


def compute_temporal_robustness(panel: pd.DataFrame) -> pd.DataFrame:
    """Summarize eligible observations in complete 12-month panel windows.

    Monthly cohorts overlap and are not independent validation samples.
    Dates without eligible observations are omitted; AUC is NaN when a
    cohort contains only one outcome class. Use a validated panel as input.
    """
    complete = panel.loc[
        panel["has_complete_horizon"] & ~panel["in_default_at_reporting"]
    ]
    if complete.empty:
        raise ValueError("No eligible observations with a complete outcome horizon.")

    monthly = (
        complete.groupby("snapshot_date", as_index=False)
        .agg(
            customers=("borrower_id", "size"),
            defaults=("observed_default_12m", "sum"),
            average_pd=("pd_12m", "mean"),
        )
        .sort_values("snapshot_date")
    )
    monthly["observed_rate"] = monthly["defaults"] / monthly["customers"]
    monthly["auc"] = [
        (
            roc_auc_score(group["observed_default_12m"], group["pd_12m"])
            if group["observed_default_12m"].nunique() == 2
            else np.nan
        )
        for _, group in complete.groupby("snapshot_date", sort=True)
    ]
    monthly["gap_percentage_points"] = 100 * (
        monthly["observed_rate"] - monthly["average_pd"]
    )
    return monthly.reset_index(drop=True)


def compute_population_stability(
    panel: pd.DataFrame, epsilon: float = 1e-6
) -> pd.DataFrame:
    """Compute rating PSI relative to the first reporting snapshot.

    All reporting dates are considered, regardless of outcome completeness.
    Rating support is the union of eligible ratings across the panel. Shares
    are clipped at epsilon and renormalized before computing PSI. A snapshot
    without eligible borrowers has undefined PSI and mean PD (NaN).
    The first snapshot must have eligible borrowers. Use a validated panel.
    """
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.integer, np.floating))
        or not np.isfinite(epsilon)
        or not 0 < epsilon < 1
    ):
        raise ValueError("Epsilon must be a finite number between zero and one.")

    dates = pd.DatetimeIndex(panel["snapshot_date"].unique()).sort_values()
    eligible = panel.loc[~panel["in_default_at_reporting"]]
    if eligible.empty or not eligible["snapshot_date"].eq(dates[0]).any():
        raise ValueError("The reference snapshot must contain eligible borrowers.")

    rating_counts = (
        eligible.groupby(["snapshot_date", "rating_grade"])
        .size()
        .unstack(fill_value=0)
        .reindex(dates, fill_value=0)
    )
    n_eligible = rating_counts.sum(axis=1)
    # Missing populations are undefined, not uniform rating distributions.
    shares = rating_counts.div(n_eligible.replace(0, np.nan), axis=0).clip(
        lower=epsilon
    )
    shares = shares.div(shares.sum(axis=1), axis=0)
    reference = shares.iloc[0]
    # Subtract logs instead of forming a ratio that may overflow for tiny epsilon.
    log_ratio = np.log(shares) - np.log(reference)
    psi = ((shares - reference) * log_ratio).sum(axis=1, min_count=1)
    stability = pd.DataFrame(
        {
            "psi": psi,
            "mean_pd": eligible.groupby("snapshot_date")["pd_12m"].mean(),
            "eligible_borrowers": n_eligible,
        }
    )
    return stability.rename_axis("snapshot_date").reset_index()


def compute_rating_migration(
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return 12-month rating migration summary and row-normalized matrix.

    Compare the first snapshot and its twelfth subsequent month-end.
    Only borrowers present and eligible at both dates are included. Rating
    differences assume an integer notch scale with higher ratings indicating
    higher risk. Matrix rows are starting ratings and columns ending ratings.
    The result is conditional on observed survival, not a full-cohort matrix.
    Use a validated panel as input.
    """
    first_snapshot = panel["snapshot_date"].min()
    end_date = first_snapshot + pd.offsets.MonthEnd(HORIZON_MONTHS)
    if not panel["snapshot_date"].eq(end_date).any():
        raise ValueError("The 12-month migration endpoint is not available.")

    eligible = panel.loc[~panel["in_default_at_reporting"]]
    start_ratings = eligible.loc[
        eligible["snapshot_date"].eq(first_snapshot), ["borrower_id", "rating_grade"]
    ]
    end_ratings = eligible.loc[
        eligible["snapshot_date"].eq(end_date), ["borrower_id", "rating_grade"]
    ]
    migration = start_ratings.merge(
        end_ratings,
        on="borrower_id",
        suffixes=("_start", "_end"),
        validate="one_to_one",
    )
    if migration.empty:
        raise ValueError("No borrowers are eligible at both migration dates.")

    start = migration["rating_grade_start"]
    end = migration["rating_grade_end"]
    # Subtract the smaller grade to avoid underflow for unsigned integers.
    notch_distance = np.maximum(start, end) - np.minimum(start, end)
    summary = pd.DataFrame(
        {
            "Measure": [
                "Borrowers eligible at both dates",
                "Same rating",
                "Within +/-1 rating notch",
                "Downgrades (higher rating number)",
                "Upgrades (lower rating number)",
            ],
            "Value": [
                len(migration),
                end.eq(start).mean(),
                notch_distance.le(1).mean(),
                end.gt(start).mean(),
                end.lt(start).mean(),
            ],
        }
    )
    matrix = pd.crosstab(
        migration["rating_grade_start"],
        migration["rating_grade_end"],
        normalize="index",
    )
    return summary, matrix
