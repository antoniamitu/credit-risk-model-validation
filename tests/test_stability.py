"""Unit and integration tests for temporal performance and rating stability."""

from collections import Counter
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_validation import EXPECTED_COLUMNS, load_panel, validate_panel
from src.stability import (
    compute_population_stability,
    compute_rating_migration,
    compute_temporal_robustness,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_panel(rows):
    """Validate hand-built observations using the production panel contract."""
    raw = pd.DataFrame(rows, columns=EXPECTED_COLUMNS)
    for column in ("snapshot_date", "recorded_default_date"):
        raw[column] = pd.to_datetime(raw[column])
    return validate_panel(raw)


@pytest.fixture
def monthly_panel():
    """Nine borrowers with migrations, defaults, exits and a late entrant."""
    dates = pd.date_range("2023-02-28", periods=14, freq="ME")
    rows = []
    pd_by_grade = {1: 0.02, 2: 0.10, 3: 0.20}

    def add(customer, month, grade, default=None, flag=0):
        rows.append((customer, dates[month], default, flag, grade, pd_by_grade[grade]))

    for month in range(14):
        add(1, month, 1)  # Stable.
        add(2, month, 1 if month < 12 else 2)  # One-notch downgrade.
        add(3, month, 3 if month < 12 else 1)  # Two-notch upgrade.
        add(9, month, 2 if month < 12 else 3)  # One-notch downgrade.
    for month in range(13):
        add(4, month, 2, dates[12], int(month < 12))  # Leap-day default.
    add(5, 0, 3, dates[4], 1)  # Early exit, known future default.
    add(6, 0, 3, dates[0])  # Initially defaulted.
    for month in (12, 13):
        add(7, month, 2)  # Late entrant, not in the migration cohort.
    for month in (0, 1):
        add(8, month, 2)  # Exit without a recorded default.
    return make_panel(rows)


def test_temporal_hand_calculation(monthly_panel):
    result = compute_temporal_robustness(monthly_panel)
    assert result.columns.tolist() == [
        "snapshot_date",
        "customers",
        "defaults",
        "average_pd",
        "observed_rate",
        "auc",
        "gap_percentage_points",
    ]
    assert result.snapshot_date.tolist() == [
        pd.Timestamp("2023-02-28"),
        pd.Timestamp("2023-03-31"),
    ]
    assert result.customers.tolist() == [7, 6]
    assert result.defaults.tolist() == [2, 1]
    means = np.array(
        [(2 * 0.02 + 3 * 0.10 + 2 * 0.20) / 7, (2 * 0.02 + 3 * 0.10 + 0.20) / 6]
    )
    rates = np.array([2 / 7, 1 / 6])
    np.testing.assert_allclose(result.average_pd, means)
    np.testing.assert_allclose(result.observed_rate, rates)
    # February: the two defaults win 3 and 4.5 of five pairwise comparisons.
    # March: the remaining default wins 3 of five comparisons (including ties).
    np.testing.assert_allclose(result.auc, [7.5 / 10, 3 / 5])
    np.testing.assert_allclose(result.gap_percentage_points, 100 * (rates - means))


@pytest.mark.parametrize("outcome", [0, 1])
def test_temporal_single_class_is_undefined(outcome):
    dates = pd.date_range("2023-02-28", periods=14, freq="ME")
    if outcome:
        rows = [
            (1, date, dates[12], int(i < 12), 2, 0.10)
            for i, date in enumerate(dates[:13])
        ]
        rows.append((2, dates[13], None, 0, 1, 0.02))
    else:
        rows = [(1, date, None, 0, 1, 0.02) for date in dates]
    result = compute_temporal_robustness(make_panel(rows))
    assert len(result) == 2
    assert result.auc.isna().all()
    assert result.defaults.eq(outcome).all()
    assert result.customers.eq(1).all()


def test_temporal_no_complete_horizon():
    panel = make_panel([(1, "2023-01-31", None, 0, 1, 0.02)])
    with pytest.raises(ValueError, match="No eligible observations"):
        compute_temporal_robustness(panel)


def test_temporal_omits_empty_eligible_months():
    dates = pd.date_range("2023-01-31", periods=15, freq="ME")
    rows = [(1, dates[0], None, 0, 1, 0.02), (2, dates[1], dates[1], 0, 2, 0.10)]
    rows += [(3, date, None, 0, 1, 0.02) for date in dates[2:]]
    result = compute_temporal_robustness(make_panel(rows))
    assert result.snapshot_date.tolist() == [dates[0], dates[2]]
    assert result.auc.isna().all()


def test_temporal_no_eligible_complete_observations():
    dates = pd.date_range("2023-01-31", periods=13, freq="ME")
    rows = [(1, dates[0], dates[0], 0, 1, 0.02)]
    rows += [(2, date, None, 0, 1, 0.02) for date in dates[1:]]
    with pytest.raises(ValueError, match="No eligible observations"):
        compute_temporal_robustness(make_panel(rows))


def test_psi_hand_calculation(monthly_panel):
    result = compute_population_stability(monthly_panel)
    assert result.columns.tolist() == [
        "snapshot_date",
        "psi",
        "mean_pd",
        "eligible_borrowers",
    ]
    assert len(result) == 14  # Includes incomplete outcome windows.
    assert result.snapshot_date.is_monotonic_increasing
    assert result.psi.iloc[0] == 0
    assert result.eligible_borrowers.iloc[[0, 1, 12, 13]].tolist() == [7, 6, 5, 5]
    assert result.mean_pd.iloc[-1] == pytest.approx((2 * 0.02 + 2 * 0.10 + 0.20) / 5)
    # Reference shares: 2/7, 3/7, 2/7; final shares: 2/5, 2/5, 1/5.
    expected = sum(
        (q - p) * log(q / p)
        for p, q in zip([2 / 7, 3 / 7, 2 / 7], [2 / 5, 2 / 5, 1 / 5])
    )
    assert result.psi.iloc[-1] == pytest.approx(expected)
    assert (result.psi >= 0).all()


@pytest.mark.parametrize("epsilon", [1e-6, 0.1, 0.4, np.float32(0.1), 1e-310, 5e-324])
def test_psi_zero_shares_and_union_of_eligible_ratings(epsilon):
    panel = make_panel(
        [
            (1, "2023-01-31", None, 0, 1, 0.02),
            (1, "2023-02-28", None, 0, 2, 0.10),
            (2, "2023-01-31", "2023-01-31", 0, 3, 0.20),
        ]
    )
    result = compute_population_stability(panel, epsilon=epsilon)
    # Grade 3 is observed only in default and is not part of the support.
    # The raw distributions [1, 0] and [0, 1] become [1,e]/(1+e) and vice versa.
    e = float(epsilon)
    expected = -2 * (1 - e) / (1 + e) * log(e)
    assert result.psi.iloc[0] == 0
    assert result.psi.iloc[1] == pytest.approx(expected, rel=1e-7)
    assert result.eligible_borrowers.tolist() == [1, 1]


def test_psi_unchanged_distribution_with_changed_population_size():
    panel = make_panel(
        [
            (1, "2023-01-31", None, 0, 1, 0.02),
            (1, "2023-02-28", None, 0, 1, 0.02),
            (2, "2023-01-31", None, 0, 2, 0.10),
            (2, "2023-02-28", None, 0, 2, 0.10),
            (3, "2023-02-28", None, 0, 1, 0.02),
            (4, "2023-02-28", None, 0, 2, 0.10),
        ]
    )
    result = compute_population_stability(panel)
    assert result.psi.tolist() == [0, 0]
    assert result.eligible_borrowers.tolist() == [2, 4]


def test_psi_empty_snapshot_is_undefined():
    panel = make_panel(
        [
            (1, "2023-01-31", None, 0, 1, 0.02),
            (2, "2023-02-28", "2023-02-28", 0, 2, 0.10),
            (3, "2023-03-31", None, 0, 1, 0.02),
        ]
    )
    result = compute_population_stability(panel)
    assert result.eligible_borrowers.tolist() == [1, 0, 1]
    assert np.isnan(result.psi.iloc[1])
    assert np.isnan(result.mean_pd.iloc[1])
    assert result.psi.iloc[[0, 2]].tolist() == [0, 0]


@pytest.mark.parametrize("later_eligible", [False, True])
def test_psi_no_eligible_reference(later_eligible):
    rows = [(1, "2023-01-31", "2023-01-31", 0, 1, 0.02)]
    if later_eligible:
        rows.append((2, "2023-02-28", None, 0, 1, 0.02))
    with pytest.raises(ValueError, match="reference snapshot"):
        compute_population_stability(make_panel(rows))


@pytest.mark.parametrize(
    "epsilon",
    [0, -0.1, 1, 2, np.nan, np.inf, -np.inf, True, np.bool_(False), "0.1", None, 1j],
)
def test_invalid_epsilon(monthly_panel, epsilon):
    with pytest.raises(ValueError, match="Epsilon"):
        compute_population_stability(monthly_panel, epsilon=epsilon)


@pytest.mark.parametrize("unsigned", [False, True])
def test_migration_hand_calculation(monthly_panel, unsigned):
    if unsigned:
        monthly_panel["rating_grade"] = monthly_panel.rating_grade.astype("uint8")
    summary, matrix = compute_rating_migration(monthly_panel)
    assert summary.Measure.tolist() == [
        "Borrowers eligible at both dates",
        "Same rating",
        "Within +/-1 rating notch",
        "Downgrades (higher rating number)",
        "Upgrades (lower rating number)",
    ]
    # Only customers 1, 2, 3 and 9 survive and are observed at both endpoints.
    # Migrations: 1->1, 1->2, 3->1, 2->3.
    np.testing.assert_allclose(summary.Value, [4, 0.25, 0.75, 0.5, 0.25])
    assert matrix.index.tolist() == [1, 2, 3]
    assert matrix.columns.tolist() == [1, 2, 3]
    np.testing.assert_allclose(matrix, [[0.5, 0.5, 0], [0, 0, 1], [1, 0, 0]])
    np.testing.assert_allclose(matrix.sum(axis=1), 1)


def test_migration_requires_exact_endpoint(monthly_panel):
    subset = monthly_panel.loc[monthly_panel.snapshot_date.lt("2024-02-29")]
    with pytest.raises(ValueError, match="endpoint is not available"):
        compute_rating_migration(subset)


def test_migration_requires_matched_eligible_borrowers():
    dates = pd.date_range("2023-01-31", periods=13, freq="ME")
    rows = [(1, dates[0], None, 0, 1, 0.02)]
    rows += [(2, date, None, 0, 1, 0.02) for date in dates[1:]]
    with pytest.raises(ValueError, match="No borrowers are eligible at both"):
        compute_rating_migration(make_panel(rows))


def test_migration_single_survivor(monthly_panel):
    summary, matrix = compute_rating_migration(
        monthly_panel.loc[monthly_panel.borrower_id.eq(3)]
    )
    np.testing.assert_allclose(summary.Value, [1, 0, 0, 0, 1])
    assert matrix.index.tolist() == [3]
    assert matrix.columns.tolist() == [1]
    assert matrix.iloc[0, 0] == 1


@pytest.mark.parametrize(
    "function",
    [
        compute_temporal_robustness,
        compute_population_stability,
        compute_rating_migration,
    ],
)
def test_order_invariance_and_input_immutability(monthly_panel, function):
    shuffled = monthly_panel.sample(frac=1, random_state=42)
    original = shuffled.copy(deep=True)
    expected = function(monthly_panel)
    actual = function(shuffled)
    pd.testing.assert_frame_equal(shuffled, original)
    if isinstance(expected, tuple):
        for left, right in zip(expected, actual):
            pd.testing.assert_frame_equal(left, right)
    else:
        pd.testing.assert_frame_equal(expected, actual)


def pairwise_auc_by_rating(grades, outcomes):
    """Compute AUC via counts of concordant and tied pairs, not sklearn."""
    good = Counter(grades[~outcomes])
    bad = Counter(grades[outcomes])
    wins = sum(
        n * m * (1 if i > j else 0.5 if i == j else 0)
        for i, n in bad.items()
        for j, m in good.items()
    )
    return wins / (sum(bad.values()) * sum(good.values()))


@pytest.mark.parametrize(
    "scenario,expected",
    [
        (
            "baseline",
            (
                0.832565,
                0.841640,
                0.0714448536,
                9068,
                9406,
                0.699128,
                0.967042,
                0.225175,
                0.075696,
            ),
        ),
        (
            "miscalibrated",
            (
                0.832565,
                0.841640,
                0.0714448536,
                9068,
                9406,
                0.699128,
                0.967042,
                0.225175,
                0.075696,
            ),
        ),
        (
            "drift",
            (
                0.800612,
                0.827748,
                0.5514533944,
                8870,
                9336,
                0.410561,
                0.805591,
                0.543488,
                0.045951,
            ),
        ),
    ],
)
def test_synthetic_stability(synthetic_data, scenario, expected):
    amin, amax, final_psi, final_n, n, same, within, down, up = expected
    panel = load_panel(DATA_DIR / f"synthetic_{scenario}.csv")
    temporal = compute_temporal_robustness(panel)
    stability = compute_population_stability(panel)
    summary, matrix = compute_rating_migration(panel)
    assert len(temporal) == 12
    assert len(stability) == 24
    assert (
        temporal.snapshot_date.tolist()
        == pd.date_range("2023-01-31", periods=12, freq="ME").tolist()
    )
    assert (
        stability.snapshot_date.tolist()
        == pd.date_range("2023-01-31", periods=24, freq="ME").tolist()
    )
    assert temporal.auc.min() == pytest.approx(amin, abs=1e-6, rel=0)
    assert temporal.auc.max() == pytest.approx(amax, abs=1e-6, rel=0)
    assert stability.psi.iloc[0] == 0
    assert stability.psi.iloc[-1] == pytest.approx(final_psi, abs=1e-8, rel=0)
    assert stability.eligible_borrowers.iloc[[0, -1]].tolist() == [9800, final_n]
    np.testing.assert_allclose(
        summary.Value, [n, same, within, down, up], atol=1e-6, rtol=0
    )
    assert matrix.shape == (10, 10)
    np.testing.assert_allclose(matrix.sum(axis=1), 1)

    # Read event truth only after computing the production diagnostics.
    events = pd.read_csv(
        DATA_DIR / "synthetic_event_truth.csv", parse_dates=["true_default_date"]
    )
    events = events.loc[events.scenario.eq(scenario)].set_index("borrower_id")
    # Use raw observed rows and true dates, not the derived eligibility flags.
    raw = pd.read_csv(
        DATA_DIR / f"synthetic_{scenario}.csv", parse_dates=["snapshot_date"]
    )
    actual_dates = raw.borrower_id.map(events.true_default_date)
    eligible = raw.loc[actual_dates.isna() | actual_dates.gt(raw.snapshot_date)].copy()
    eligible["actual_date"] = actual_dates.loc[eligible.index]
    reference = Counter(
        eligible.loc[
            eligible.snapshot_date.eq(stability.snapshot_date.iloc[0]), "rating_grade"
        ]
    )
    support = sorted(eligible.rating_grade.unique())
    p = [reference[g] / sum(reference.values()) for g in support]
    # All ten grades have positive shares at every synthetic snapshot.
    for row in stability.itertuples(index=False):
        group = eligible.loc[eligible.snapshot_date.eq(row.snapshot_date)]
        counts = Counter(group.rating_grade)
        q = [counts[g] / len(group) for g in support]
        assert min(q) > 1e-6
        assert row.eligible_borrowers == len(group)
        assert row.mean_pd == pytest.approx(group.pd_12m.mean())
        assert row.psi == pytest.approx(
            sum((b - a) * log(b / a) for a, b in zip(p, q)), abs=1e-12
        )
    for row in temporal.itertuples(index=False):
        group = eligible.loc[eligible.snapshot_date.eq(row.snapshot_date)]
        outcomes = group.actual_date.le(
            row.snapshot_date + pd.offsets.MonthEnd(12)
        ).to_numpy()
        assert row.customers == len(group)
        assert row.defaults == outcomes.sum()
        assert row.average_pd == pytest.approx(group.pd_12m.mean())
        assert row.observed_rate == pytest.approx(outcomes.mean())
        assert row.auc == pytest.approx(
            pairwise_auc_by_rating(group.rating_grade.to_numpy(), outcomes)
        )
        assert row.gap_percentage_points == pytest.approx(
            100 * (outcomes.mean() - group.pd_12m.mean())
        )
    start = (
        eligible.loc[eligible.snapshot_date.eq(pd.Timestamp("2023-01-31"))]
        .set_index("borrower_id")
        .rating_grade.to_dict()
    )
    end = (
        eligible.loc[eligible.snapshot_date.eq(pd.Timestamp("2024-01-31"))]
        .set_index("borrower_id")
        .rating_grade.to_dict()
    )
    transitions = Counter((start[i], end[i]) for i in start.keys() & end.keys())
    count = sum(transitions.values())
    expected_matrix = [
        [transitions[i, j] / sum(transitions[i, k] for k in support) for j in support]
        for i in support
    ]
    np.testing.assert_allclose(matrix, expected_matrix, atol=1e-12, rtol=0)
    expected_summary = [
        count,
        sum(v for (i, j), v in transitions.items() if i == j) / count,
        sum(v for (i, j), v in transitions.items() if abs(i - j) <= 1) / count,
        sum(v for (i, j), v in transitions.items() if j > i) / count,
        sum(v for (i, j), v in transitions.items() if j < i) / count,
    ]
    np.testing.assert_allclose(summary.Value, expected_summary, atol=1e-12, rtol=0)


def test_synthetic_stability_scenario_invariance(synthetic_data):
    baseline = load_panel(DATA_DIR / "synthetic_baseline.csv")
    miscalibrated = load_panel(DATA_DIR / "synthetic_miscalibrated.csv")
    drift = load_panel(DATA_DIR / "synthetic_drift.csv")
    a, b = (compute_temporal_robustness(p) for p in (baseline, miscalibrated))
    pd.testing.assert_frame_equal(
        a.drop(columns=["average_pd", "gap_percentage_points"]),
        b.drop(columns=["average_pd", "gap_percentage_points"]),
    )
    assert (a.average_pd > b.average_pd).all()
    a, b, c = (
        compute_population_stability(p) for p in (baseline, miscalibrated, drift)
    )
    pd.testing.assert_frame_equal(a.drop(columns="mean_pd"), b.drop(columns="mean_pd"))
    assert (a.mean_pd > b.mean_pd).all()
    assert c.psi.iloc[-1] > a.psi.iloc[-1]
    a, b, c = (compute_rating_migration(p) for p in (baseline, miscalibrated, drift))
    for left, right in zip(a, b):
        pd.testing.assert_frame_equal(left, right)
    assert c[0].Value.iloc[3] > a[0].Value.iloc[3]


def test_temporal_auc_ranks_pd_not_rating():
    dates = pd.date_range("2023-01-31", periods=13, freq="ME")
    rows = [(1, dates[0], dates[6], 1, 1, 0.30), (2, dates[0], None, 0, 2, 0.05)]
    rows += [
        (1, date, dates[6], int(i < 6), 1, 0.30) for i, date in enumerate(dates[1:7], 1)
    ]
    rows += [(2, date, None, 0, 2, 0.05) for date in dates[1:]]
    result = compute_temporal_robustness(make_panel(rows))
    assert result.auc.tolist() == [1.0]
