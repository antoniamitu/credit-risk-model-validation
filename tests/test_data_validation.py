"""Unit and integration tests for monthly panel validation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    EXPECTED_COLUMNS,
    analyze_panel_mechanics,
    build_rating_profile,
    load_panel,
    select_primary_cohort,
    summarize_panel,
    validate_panel,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def raw_panel():
    """A hand-built panel spanning a leap-year month-end boundary."""
    dates = pd.date_range("2023-02-28", periods=14, freq="ME")
    rows = []

    def add(customer, month, rating, default=None, flag=0):
        rows.append(
            (customer, dates[month], default, flag, rating, {1: 0.02, 2: 0.10}[rating])
        )

    for month in range(14):
        add(1, month, 1)  # Survives to the final snapshot.
    add(2, 0, 2, dates[0])  # Initially defaulted.
    for month in range(3):
        add(3, month, 2, dates[2], int(month < 2))
    add(4, 0, 2, dates[2], 1)
    add(4, 1, 2, dates[2], 1)
    add(4, 2, 2, dates[3], 1)  # Terminal default-date rollover.
    add(5, 0, 2, dates[4], 1)  # Early exit with recorded future default.
    add(6, 0, 1)
    add(6, 1, 1)  # Other exit, without recorded default.
    add(7, 13, 1)  # Late entrant.
    for month in range(13):
        add(8, month, 2, dates[12], int(month < 12))  # Leap-day default.

    frame = pd.DataFrame(rows, columns=EXPECTED_COLUMNS)
    frame["recorded_default_date"] = pd.to_datetime(frame["recorded_default_date"])
    return frame


def test_load_panel_round_trip(raw_panel, tmp_path):
    path = tmp_path / "panel.csv"
    raw_panel.to_csv(path, index=False, date_format="%Y-%m-%d")
    actual = load_panel(path)
    pd.testing.assert_frame_equal(actual, validate_panel(raw_panel), check_dtype=False)
    for column in ("snapshot_date", "recorded_default_date"):
        assert pd.api.types.is_datetime64_any_dtype(actual[column])
    assert actual["recorded_default_date"].isna().any()


@pytest.mark.parametrize("column", ["snapshot_date", "recorded_default_date"])
def test_load_panel_rejects_non_iso_dates(raw_panel, tmp_path, column):
    raw_panel[column] = raw_panel[column].dt.strftime("%d.%m.%Y")
    path = tmp_path / "invalid.csv"
    raw_panel.to_csv(path, index=False)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        load_panel(path)


def test_sorting_and_input_immutability(raw_panel):
    shuffled = raw_panel.sample(frac=1, random_state=42)
    before = shuffled.copy(deep=True)
    result = validate_panel(shuffled)
    pd.testing.assert_frame_equal(shuffled, before)
    pd.testing.assert_frame_equal(result, validate_panel(raw_panel))


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_datetime_resolution(raw_panel, unit):
    expected = validate_panel(raw_panel)
    for column in ("snapshot_date", "recorded_default_date"):
        raw_panel[column] = raw_panel[column].astype(f"datetime64[{unit}]")
    actual = validate_panel(raw_panel)
    for column in (
        "default_at_reporting",
        "rollover_default_row",
        "has_complete_horizon",
    ):
        pd.testing.assert_series_equal(actual[column], expected[column])


def test_calendar_horizon_includes_leap_day(raw_panel):
    panel = validate_panel(raw_panel)
    first = panel.loc[panel["borrower_id"].eq(8)].iloc[0]
    assert first["snapshot_date"] == pd.Timestamp("2023-02-28")
    assert first["recorded_default_date"] == pd.Timestamp("2024-02-29")
    assert (first["recorded_default_date"] - first["snapshot_date"]).days == 366
    assert first["months_until_default"] == 12
    assert first["observed_default_12m"] == 1
    assert first["has_complete_horizon"]
    complete = panel.loc[panel["has_complete_horizon"], "snapshot_date"].unique()
    assert list(complete) == [pd.Timestamp("2023-02-28"), pd.Timestamp("2023-03-31")]
    assert not panel.loc[
        panel["snapshot_date"].eq("2024-03-31"), "has_complete_horizon"
    ].any()


def test_default_eligibility_and_panel_summary(raw_panel):
    panel = validate_panel(raw_panel)
    same_day = panel.loc[panel["default_at_reporting"], "borrower_id"]
    rollover = panel.loc[panel["rollover_default_row"], "borrower_id"]
    assert set(same_day) == {2, 3, 8}
    assert rollover.tolist() == [4]
    assert panel["in_default_at_reporting"].sum() == 4
    summary = summarize_panel(panel).set_index("Measure")["Value"]
    assert summary["Observations"] == 38
    assert summary["Unique customers"] == 8
    assert summary["Monthly reporting dates"] == 14
    assert summary["Same-day defaults"] == 3
    assert summary["Rollover default rows"] == 1
    assert summary["Excluded in-default rows"] == 4
    assert summary["Duplicate customer-date pairs"] == 0
    assert summary["Last complete reporting date"] == pd.Timestamp("2023-03-31").date()


def test_mechanics_and_primary_cohort(raw_panel):
    panel = validate_panel(raw_panel)
    mechanics, early_ids = analyze_panel_mechanics(panel)
    measures = mechanics.set_index("Measure")["Value"]
    assert early_ids == {5}
    assert measures["Customers entering after the first snapshot"] == 1
    assert measures["Customers leaving before the final snapshot"] == 6
    assert measures["Exits on an identified default date"] == 4
    assert measures["Other exits without recorded future default"] == 1
    assert measures["Customers remaining at final snapshot"] == 2
    primary = select_primary_cohort(panel, early_ids)
    assert set(primary["borrower_id"]) == {1, 3, 4, 5, 6, 8}
    assert primary["borrower_id"].is_unique
    assert primary["observed_default_12m"].sum() == 4
    assert primary.loc[
        primary["early_exit_future_default"], "borrower_id"
    ].tolist() == [5]


def test_single_observation_default_history_is_ambiguous(raw_panel):
    """Different latent default histories can have the same reported fields."""
    # Borrower 5 truly defaults in June; borrower 9 is already defaulted
    # in February, but its only reported default date is incorrectly rolled.
    extra = raw_panel.loc[raw_panel["borrower_id"].eq(5)].copy()
    extra["borrower_id"] = 9
    observed = pd.concat([raw_panel, extra], ignore_index=True)
    latent_defaults = {5: pd.Timestamp("2023-06-30"), 9: pd.Timestamp("2023-02-28")}
    assert latent_defaults[5] != latent_defaults[9]

    panel = validate_panel(observed)
    _, early_ids = analyze_panel_mechanics(panel)
    primary = select_primary_cohort(panel, early_ids).set_index("borrower_id")
    pd.testing.assert_series_equal(primary.loc[5], primary.loc[9], check_names=False)
    assert {5, 9}.issubset(early_ids)
    assert primary.loc[[5, 9], "early_exit_future_default"].all()
    # The detection rule cannot establish the true initial default status.
    assert not primary.loc[[5, 9], "in_default_at_reporting"].any()


def test_rating_profile(raw_panel):
    panel = validate_panel(raw_panel)
    _, early_ids = analyze_panel_mechanics(panel)
    profile = build_rating_profile(panel, select_primary_cohort(panel, early_ids))
    expected = pd.DataFrame(
        {
            "rating_grade": [1, 2],
            "customers": [2, 4],
            "predicted_pd": [0.02, 0.10],
            "defaults": [0, 4],
            "observed_default_rate": [0.0, 1.0],
        }
    )
    pd.testing.assert_frame_equal(profile, expected, check_dtype=False)


@pytest.mark.parametrize(
    "column,value,message",
    [
        ("pd_12m", 0.0, "strictly between"),
        ("pd_12m", 1.0, "strictly between"),
        ("pd_12m", -0.1, "strictly between"),
        ("pd_12m", 1.1, "strictly between"),
        ("pd_12m", np.inf, "finite"),
        ("pd_12m", np.nan, "missing values"),
        ("pd_12m", "bad", "real numeric"),
        ("pd_12m", True, "real numeric"),
        ("pd_12m", 0.1 + 0.2j, "real numeric"),
        ("borrower_id", 0, "positive integers"),
        ("borrower_id", 1.5, "positive integers"),
        ("rating_grade", -1, "positive integers"),
        ("rating_grade", 1.5, "positive integers"),
        ("observed_default_12m", 2, "binary"),
        ("observed_default_12m", 1, "inconsistent"),
        ("snapshot_date", pd.NaT, "missing values"),
        ("snapshot_date", pd.Timestamp("2023-02-27"), "month-end"),
        ("snapshot_date", pd.Timestamp("2023-02-28 01:00"), "month-end"),
        ("recorded_default_date", pd.Timestamp("2023-01-31"), "before"),
        ("recorded_default_date", pd.Timestamp("2024-04-30"), "observation period"),
        ("recorded_default_date", pd.Timestamp("2024-03-31"), "outcome horizon"),
    ],
)
def test_rejects_invalid_values(raw_panel, column, value, message):
    # Assign using a compatible dtype to avoid pandas-dependent cast warnings.
    if isinstance(value, (str, bool, complex)):
        raw_panel[column] = raw_panel[column].astype(object)
    elif isinstance(value, float) and not pd.api.types.is_float_dtype(
        raw_panel[column]
    ):
        raw_panel[column] = raw_panel[column].astype(float)
    raw_panel.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_panel(raw_panel)


def test_rejects_empty_panel(raw_panel):
    with pytest.raises(ValueError, match="empty"):
        validate_panel(raw_panel.iloc[:0])


def test_rejects_unexpected_schema(raw_panel):
    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_panel(raw_panel.drop(columns="pd_12m"))


def test_rejects_duplicate_observations(raw_panel):
    duplicate = pd.concat([raw_panel, raw_panel.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate customer-reporting-date"):
        validate_panel(duplicate)


def test_rejects_timezone_aware_dates(raw_panel):
    raw_panel["snapshot_date"] = raw_panel["snapshot_date"].dt.tz_localize("UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        validate_panel(raw_panel)


def test_rejects_missing_borrower_month(raw_panel):
    with pytest.raises(ValueError, match="consecutive monthly snapshots"):
        validate_panel(raw_panel.drop(index=1))


def test_rejects_missing_global_month(raw_panel):
    subset = raw_panel.loc[
        (raw_panel["borrower_id"].eq(1) & raw_panel["snapshot_date"].eq("2023-02-28"))
        | raw_panel["borrower_id"].eq(7)
    ]
    with pytest.raises(ValueError, match="missing monthly reporting snapshots"):
        validate_panel(subset)


def test_rejects_incomplete_primary_horizon(raw_panel):
    panel = validate_panel(raw_panel.loc[raw_panel["borrower_id"].eq(6)])
    with pytest.raises(ValueError, match="insufficient forward observation time"):
        select_primary_cohort(panel, set())


def test_accepts_single_class_primary(raw_panel):
    panel = validate_panel(raw_panel.loc[raw_panel["borrower_id"].eq(1)])
    primary = select_primary_cohort(panel, set())
    assert len(primary) == 1
    assert primary["observed_default_12m"].tolist() == [0]


def test_rejects_empty_eligible_primary(raw_panel):
    subset = raw_panel.loc[
        raw_panel["borrower_id"].eq(2)
        | (raw_panel["borrower_id"].eq(1) & raw_panel["snapshot_date"].gt("2023-02-28"))
    ]
    panel = validate_panel(subset)
    with pytest.raises(ValueError, match="no eligible borrowers"):
        select_primary_cohort(panel, set())


@pytest.mark.parametrize("nonmonotonic", [False, True])
def test_rejects_invalid_rating_mapping(raw_panel, nonmonotonic):
    if nonmonotonic:
        raw_panel.loc[raw_panel["rating_grade"].eq(1), "pd_12m"] = 0.20
        message = "not increasing"
    else:
        raw_panel.loc[0, "pd_12m"] = 0.03
        message = "not constant"
    panel = validate_panel(raw_panel)
    _, early_ids = analyze_panel_mechanics(panel)
    with pytest.raises(ValueError, match=message):
        build_rating_profile(panel, select_primary_cohort(panel, early_ids))


@pytest.mark.parametrize(
    "scenario,rows,defaults,rollovers,early_exits,expected_defaults",
    [
        ("baseline", 227304, 394, 135, 19, 405.9),
        ("miscalibrated", 227304, 394, 135, 19, 92.07975),
        ("drift", 225522, 464, 170, 23, 456.0214),
    ],
)
def test_synthetic_scenario(
    scenario,
    rows,
    defaults,
    rollovers,
    early_exits,
    expected_defaults,
    synthetic_data,
):
    """Compare independently selected cohorts with simulation truth."""
    panel = load_panel(DATA_DIR / f"synthetic_{scenario}.csv")
    _, early_ids = analyze_panel_mechanics(panel)
    primary = select_primary_cohort(panel, early_ids)
    profile = build_rating_profile(panel, primary)

    assert len(panel) == rows
    assert len(primary) == 9800
    assert primary["observed_default_12m"].sum() == defaults
    assert primary["pd_12m"].sum() == pytest.approx(expected_defaults, abs=1e-8, rel=0)
    assert panel["rollover_default_row"].sum() == rollovers
    assert len(early_ids) == early_exits
    assert len(profile) == 10
    assert profile["customers"].sum() == len(primary)
    assert profile["defaults"].sum() == defaults
    complete = panel.loc[panel["has_complete_horizon"], "snapshot_date"]
    assert complete.nunique() == 12
    assert complete.max() == pd.Timestamp("2023-12-31")

    # Truth is read only after validation and cohort selection are complete.
    events = pd.read_csv(
        DATA_DIR / "synthetic_event_truth.csv", parse_dates=["true_default_date"]
    )
    events = events.loc[events["scenario"].eq(scenario)].set_index("borrower_id")
    assert events.index.is_unique
    assert set(early_ids) == set(events.index[events["early_exit"]])
    assert set(panel.loc[panel["rollover_default_row"], "borrower_id"]) == set(
        events.index[events["rollover"]]
    )
    assert set(primary["borrower_id"]) == set(
        events.index[~events["initially_defaulted"]]
    )
    actual_dates = panel["borrower_id"].map(events["true_default_date"])
    assert (
        panel["in_default_at_reporting"]
        .eq(panel["snapshot_date"].eq(actual_dates))
        .all()
    )
    eligible = panel["has_complete_horizon"] & ~panel["in_default_at_reporting"]
    dates = panel.loc[eligible, "snapshot_date"]
    actual = actual_dates.loc[eligible]
    expected_flags = actual.gt(dates) & actual.le(dates + pd.offsets.MonthEnd(12))
    assert (
        panel.loc[eligible, "observed_default_12m"].eq(expected_flags.astype(int)).all()
    )

    truth = pd.read_csv(DATA_DIR / "synthetic_truth.csv")
    mapping = truth.loc[truth["scenario"].eq(scenario)].set_index("rating_grade")[
        "model_pd"
    ]
    np.testing.assert_array_equal(
        panel["pd_12m"].to_numpy(), panel["rating_grade"].map(mapping).to_numpy()
    )
