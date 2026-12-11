"""Load and validate monthly borrower-level credit risk panels."""

from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "borrower_id",
    "snapshot_date",
    "recorded_default_date",
    "observed_default_12m",
    "rating_grade",
    "pd_12m",
]
HORIZON_MONTHS = 12


def load_panel(path: str | Path) -> pd.DataFrame:
    """Read an ISO-dated CSV and return a validated, enriched panel."""
    data = pd.read_csv(path, encoding="utf-8-sig")
    if data.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {data.columns.tolist()}")

    for column in ("snapshot_date", "recorded_default_date"):
        values = data[column].dropna().astype(str)
        if not values.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            raise ValueError(f"{column} must use YYYY-MM-DD dates.")
        data[column] = pd.to_datetime(data[column], format="%Y-%m-%d", errors="raise")

    return validate_panel(data)


def validate_panel(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw schema and derive outcome and eligibility fields.

    The contract is a monthly, month-end panel with a 12-snapshot outcome
    horizon and strictly interior PDs. Observations must be consecutive
    within each borrower history. Missing default dates are permitted.
    Default is assumed to be an absorbing state. An identified default
    row, including a terminal rollover, must be the borrower's final
    observation. This assumption is not enforced by the validator.
    Post-default observations and returns to performing status are
    outside the supported scope.

    The input is not modified.
    """
    if data.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {data.columns.tolist()}")
    if data.empty:
        raise ValueError("The panel must not be empty.")
    if data.drop(columns="recorded_default_date").isna().any().any():
        raise ValueError("Unexpected missing values in essential fields.")
    if data.duplicated(["borrower_id", "snapshot_date"]).any():
        raise ValueError("Duplicate customer-reporting-date observations.")

    for column in ("borrower_id", "rating_grade", "observed_default_12m", "pd_12m"):
        if (
            not pd.api.types.is_numeric_dtype(data[column])
            or pd.api.types.is_complex_dtype(data[column])
            or pd.api.types.is_bool_dtype(data[column])
        ):
            raise ValueError(f"{column} must contain real numeric values.")
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite values.")

    for column in ("borrower_id", "rating_grade"):
        if not (data[column].gt(0) & data[column].mod(1).eq(0)).all():
            raise ValueError(f"{column} must contain positive integers.")
    if not data["observed_default_12m"].isin([0, 1]).all():
        raise ValueError("The default indicator must be binary.")
    if not data["pd_12m"].between(0, 1, inclusive="neither").all():
        raise ValueError("PDs must lie strictly between zero and one.")

    for column in ("snapshot_date", "recorded_default_date"):
        if not pd.api.types.is_datetime64_any_dtype(data[column]) or isinstance(
            data[column].dtype, pd.DatetimeTZDtype
        ):
            raise ValueError(f"{column} must contain timezone-naive datetime values.")
        dates = data[column].dropna()
        if not (dates.dt.is_month_end & dates.eq(dates.dt.normalize())).all():
            raise ValueError(f"{column} must contain month-end dates without times.")

    panel = data.sort_values(["borrower_id", "snapshot_date"]).reset_index(drop=True)
    reporting = panel["snapshot_date"]
    default = panel["recorded_default_date"]
    last_snapshot_date = reporting.max()

    month_index = reporting.dt.year * 12 + reporting.dt.month
    if month_index.groupby(panel["borrower_id"]).diff().dropna().ne(1).any():
        raise ValueError("Borrower observations must be consecutive monthly snapshots.")

    snapshots = np.sort(month_index.unique())
    if np.any(np.diff(snapshots) != 1):
        raise ValueError("The panel has missing monthly reporting snapshots.")
    if default.gt(last_snapshot_date).any():
        raise ValueError("A recorded default date exceeds the observation period.")

    months_until_default = (
        (default.dt.year - reporting.dt.year) * 12
        + default.dt.month
        - reporting.dt.month
    )
    if months_until_default.dropna().lt(0).any():
        raise ValueError("Some defaults are dated before their reporting dates.")
    if months_until_default.dropna().gt(HORIZON_MONTHS).any():
        raise ValueError("A recorded default date exceeds the outcome horizon.")

    expected_indicator = months_until_default.between(1, HORIZON_MONTHS).astype(int)
    if not panel["observed_default_12m"].eq(expected_indicator).all():
        raise ValueError("The default flag is inconsistent with the 12-month horizon.")

    panel["months_until_default"] = months_until_default
    panel["default_at_reporting"] = reporting.eq(default)
    panel["previous_recorded_default_date"] = panel.groupby("borrower_id")[
        "recorded_default_date"
    ].shift()
    # A previous reported default date matching the current snapshot indicates
    # a possible terminal date rollover, not a confirmed economic re-default.
    panel["rollover_default_row"] = (
        reporting.eq(panel["previous_recorded_default_date"])
        & ~panel["default_at_reporting"]
    )
    panel["in_default_at_reporting"] = (
        panel["default_at_reporting"] | panel["rollover_default_row"]
    )
    panel["has_complete_horizon"] = (
        reporting + pd.offsets.MonthEnd(HORIZON_MONTHS) <= last_snapshot_date
    )
    return panel


def summarize_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Summarize a validated panel for the data-quality review."""
    last_date = panel["snapshot_date"].max()
    complete_dates = panel.loc[panel["has_complete_horizon"], "snapshot_date"]
    measures = {
        "Observations": len(panel),
        "Unique customers": panel["borrower_id"].nunique(),
        "Monthly reporting dates": panel["snapshot_date"].nunique(),
        "First reporting date": panel["snapshot_date"].min().date(),
        "Last reporting date": last_date.date(),
        "Rating buckets": panel["rating_grade"].nunique(),
        "PD minimum": panel["pd_12m"].min(),
        "PD maximum": panel["pd_12m"].max(),
        "Same-day defaults": int(panel["default_at_reporting"].sum()),
        "Rollover default rows": int(panel["rollover_default_row"].sum()),
        "Excluded in-default rows": int(panel["in_default_at_reporting"].sum()),
        "Missing recorded default date": int(
            panel["recorded_default_date"].isna().sum()
        ),
        "Duplicate customer-date pairs": int(
            panel.duplicated(["borrower_id", "snapshot_date"]).sum()
        ),
        "Last complete reporting date": (
            complete_dates.max().date() if not complete_dates.empty else pd.NaT
        ),
    }
    return pd.DataFrame(list(measures.items()), columns=["Measure", "Value"])


def analyze_panel_mechanics(panel: pd.DataFrame) -> tuple[pd.DataFrame, set]:
    """Summarize entry and exit patterns and identify early-exit borrowers.

    Operates on a validated panel. Early exits are observable candidates,
    not necessarily proven performing borrowers in an external dataset.
    """
    first_snapshot = panel["snapshot_date"].min()
    final_snapshot = panel["snapshot_date"].max()
    first_seen = panel.groupby("borrower_id")["snapshot_date"].min()
    last_seen = panel.groupby("borrower_id")["snapshot_date"].transform("max")
    exit_rows = panel.loc[
        last_seen.eq(panel["snapshot_date"]) & last_seen.lt(final_snapshot)
    ]
    early_exit = ~exit_rows["in_default_at_reporting"] & exit_rows[
        "observed_default_12m"
    ].eq(1)
    early_exit_ids = set(exit_rows.loc[early_exit, "borrower_id"])

    measures = {
        "Customers entering after the first snapshot": int(
            first_seen.gt(first_snapshot).sum()
        ),
        "Customers leaving before the final snapshot": len(exit_rows),
        "Exits on an identified default date": int(
            exit_rows["in_default_at_reporting"].sum()
        ),
        "Early exits with a recorded future default": int(early_exit.sum()),
        "Other exits without recorded future default": int(
            (
                ~exit_rows["in_default_at_reporting"]
                & exit_rows["observed_default_12m"].eq(0)
            ).sum()
        ),
        "Customers remaining at final snapshot": panel.loc[
            panel["snapshot_date"].eq(final_snapshot), "borrower_id"
        ].nunique(),
    }
    return (
        pd.DataFrame(list(measures.items()), columns=["Measure", "Value"]),
        early_exit_ids,
    )


def select_primary_cohort(panel: pd.DataFrame, early_exit_ids: set) -> pd.DataFrame:
    """Select eligible borrowers at the first snapshot of a validated panel.

    Keep early exits in the primary cohort and flag them for sensitivity analysis.
    Complete horizon refers to the panel observation period, not individual
    borrower follow-up. Outcome-class checks belong to discrimination metrics.
    """
    first_snapshot_date = panel["snapshot_date"].min()
    first_snapshot = panel["snapshot_date"].eq(first_snapshot_date)
    if not panel.loc[first_snapshot, "has_complete_horizon"].all():
        raise ValueError(
            "The primary cohort has insufficient forward observation time."
        )
    primary = panel.loc[first_snapshot & ~panel["in_default_at_reporting"]].copy()
    if primary.empty:
        raise ValueError("The primary cohort contains no eligible borrowers.")
    if primary["borrower_id"].duplicated().any():
        raise ValueError(
            "The primary sample must contain one observation per customer."
        )
    primary["early_exit_future_default"] = primary["borrower_id"].isin(early_exit_ids)
    return primary.reset_index(drop=True)


def build_rating_profile(panel: pd.DataFrame, primary: pd.DataFrame) -> pd.DataFrame:
    """Check the fixed rating-PD mapping and summarize the primary cohort."""
    pd_by_rating = panel.groupby("rating_grade")["pd_12m"].nunique()
    if not pd_by_rating.eq(1).all():
        raise ValueError("PD is not constant within a rating bucket.")
    rating_pd = panel.groupby("rating_grade")["pd_12m"].first().sort_index()
    if not rating_pd.is_monotonic_increasing:
        raise ValueError("PDs are not increasing with the stated rating order.")

    rating_profile = (
        primary.groupby("rating_grade", as_index=False)
        .agg(
            customers=("borrower_id", "size"),
            predicted_pd=("pd_12m", "mean"),
            defaults=("observed_default_12m", "sum"),
        )
        .sort_values("rating_grade")
    )
    rating_profile["observed_default_rate"] = (
        rating_profile["defaults"] / rating_profile["customers"]
    )
    return rating_profile.reset_index(drop=True)
