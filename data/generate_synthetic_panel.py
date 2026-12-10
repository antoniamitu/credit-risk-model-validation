from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

N_BORROWERS = 10_000
N_INITIAL_DEFAULTS = 200
SEED = 42
HORIZON_MONTHS = 12
N_RATINGS = 10
DEFAULT_STATE = N_RATINGS
N_SNAPSHOTS = 24
REPORTING_DATES = pd.date_range("2023-01-31", periods=N_SNAPSHOTS, freq="ME")
INITIAL_COUNTS = np.array([4000, 1700, 1000, 750, 600, 500, 400, 350, 300, 200])
TARGET_PD = np.array(
    [0.005, 0.012, 0.022, 0.038, 0.060, 0.085, 0.120, 0.170, 0.230, 0.300]
)
EARLY_EXIT_SHARE = 0.05
ROLLOVER_SHARE = 0.20
CALIBRATION_INTERCEPT = 0.40
CALIBRATION_SLOPE = 0.65
PD_DECIMALS = 6


def build_transition_matrix(monthly_default, upgrade=0.015, downgrade=0.025):
    """Build the monthly rating transition matrix."""
    matrix = np.zeros((N_RATINGS + 1, N_RATINGS + 1))
    for i, default in enumerate(monthly_default):
        up = upgrade if i > 0 else 0.0
        down = downgrade if i < N_RATINGS - 1 else 0.0
        matrix[i, i] = 1.0 - default - up - down
        matrix[i, DEFAULT_STATE] = default
        if i > 0:
            matrix[i, i - 1] = up
        if i < N_RATINGS - 1:
            matrix[i, i + 1] = down
    # Default is an absorbing state.
    matrix[DEFAULT_STATE, DEFAULT_STATE] = 1.0
    if np.any(matrix < 0) or not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("Invalid transition matrix.")
    return matrix


def theoretical_pd(matrix):
    """Calculate 12-month default probabilities."""
    return np.linalg.matrix_power(matrix, HORIZON_MONTHS)[:N_RATINGS, DEFAULT_STATE]


def calibrate_monthly_default(target_pd, upgrade=0.015, downgrade=0.025):
    """Fit monthly default probabilities to annual PD targets."""
    initial_guess = 1 - (1 - target_pd) ** (1 / HORIZON_MONTHS)

    def residuals(monthly_default):
        return (
            theoretical_pd(build_transition_matrix(monthly_default, upgrade, downgrade))
            - target_pd
        )

    result = least_squares(
        residuals,
        initial_guess,
        bounds=(0, 1 - upgrade - downgrade),
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-14,
    )
    if not result.success or not np.allclose(result.fun, 0, atol=1e-10):
        raise RuntimeError("Monthly default calibration failed.")
    return result.x


def simulate_trajectories(matrix, initial_states, rng):
    """Simulate monthly states for all borrowers simultaneously."""
    states = np.empty((len(initial_states), N_SNAPSHOTS), dtype=np.int16)
    states[:, 0] = initial_states
    # Sample categorical transitions using cumulative probabilities.
    cdf = np.cumsum(matrix, axis=1)
    cdf[:, -1] = 1.0
    for month in range(1, N_SNAPSHOTS):
        previous = states[:, month - 1]
        current = previous.copy()
        performing = previous != DEFAULT_STATE
        draws = rng.random(performing.sum())
        current[performing] = (draws[:, None] >= cdf[previous[performing]]).sum(axis=1)
        states[:, month] = current
    return states


def to_panel(states, model_pd):
    """Convert simulated states into a clean borrower-month panel."""
    defaulted = states == DEFAULT_STATE
    first_default = np.where(defaulted.any(axis=1), defaulted.argmax(axis=1), -1)
    months = np.arange(N_SNAPSHOTS)
    observed = (first_default[:, None] == -1) | (
        months[None, :] <= first_default[:, None]
    )
    borrower, month = np.nonzero(observed)
    rating = states[borrower, month].copy()
    terminal = rating == DEFAULT_STATE
    later_default = terminal & (month > 0)
    # Retain the last performing rating at default.
    rating[later_default] = states[borrower[later_default], month[later_default] - 1]
    rating[terminal & (month == 0)] = N_RATINGS - 1
    dates = REPORTING_DATES.to_numpy(dtype="datetime64[ns]")
    default_month = first_default[borrower]
    default_date = np.full(
        len(borrower), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"
    )
    has_default = default_month >= 0
    months_until_default = default_month - month
    # Record only dates in the current or next 12 snapshots.
    within_horizon = (
        has_default
        & (months_until_default >= 0)
        & (months_until_default <= HORIZON_MONTHS)
    )
    default_date[within_horizon] = dates[default_month[within_horizon]]
    flag = (
        has_default
        & (months_until_default >= 1)
        & (months_until_default <= HORIZON_MONTHS)
    ).astype(int)
    return pd.DataFrame(
        {
            "borrower_id": borrower + 1,
            "snapshot_date": dates[month],
            "recorded_default_date": default_date,
            "observed_default_12m": flag,
            "rating_grade": rating + 1,
            "pd_12m": model_pd[rating],
        }
    )


def check_clean_panel(panel, name):
    """Check temporal consistency and summarize the clean panel."""
    reporting = panel["snapshot_date"]
    default = panel["recorded_default_date"]
    same_day = reporting.eq(default)
    first = reporting.eq(REPORTING_DATES[0])
    primary = panel.loc[first & ~same_day]
    last = panel.groupby("borrower_id")["snapshot_date"].transform("max")
    months_to_default = (
        (default.dt.year - reporting.dt.year) * 12
        + default.dt.month
        - reporting.dt.month
    )
    assert not panel.duplicated(["borrower_id", "snapshot_date"]).any()
    assert (
        panel["observed_default_12m"]
        .eq(months_to_default.between(1, HORIZON_MONTHS).fillna(False).astype(int))
        .all()
    )
    assert months_to_default.dropna().between(0, HORIZON_MONTHS).all()
    assert default.notna().sum() == panel["observed_default_12m"].sum() + same_day.sum()
    assert reporting[same_day].eq(last[same_day]).all()
    assert panel["borrower_id"].nunique() == N_BORROWERS
    assert (first & same_day).sum() == N_INITIAL_DEFAULTS
    assert len(primary) == N_BORROWERS - N_INITIAL_DEFAULTS
    np.testing.assert_array_equal(
        primary["rating_grade"].value_counts().reindex(range(1, N_RATINGS + 1)),
        INITIAL_COUNTS,
    )
    assert primary["borrower_id"].is_unique
    assert primary["observed_default_12m"].nunique() == 2
    assert panel["rating_grade"].between(1, N_RATINGS).all()
    assert panel["pd_12m"].between(0, 1, inclusive="neither").all()
    assert (last.lt(REPORTING_DATES[-1]) & reporting.eq(last) & ~same_day).sum() == 0
    print(f"\n{name}")
    print(f"Rows: {len(panel):,}")
    print(f"Initial borrowers: {first.sum():,}")
    print(f"Initially defaulted: {(first & same_day).sum():,}")
    print(f"New defaults over the panel: {(same_day & ~first).sum():,}")
    print(f"Eligible initial borrowers: {len(primary):,}")
    print(f"Observed 12-month defaults: {primary['observed_default_12m'].sum():,}")
    print(f"Expected 12-month defaults: {primary['pd_12m'].sum():.2f}")
    print(f"Observed default rate: {primary['observed_default_12m'].mean():.2%}")
    print(f"Mean PD: {primary['pd_12m'].mean():.2%}")
    print("Clean panel checks passed.")


def apply_reporting_anomalies(clean_panel, rng):
    """Inject disjoint early exits and terminal default-date rollovers."""
    panel = clean_panel.copy()
    first = panel["snapshot_date"].eq(REPORTING_DATES[0])
    candidates = panel.loc[
        first & panel["observed_default_12m"].eq(1), "borrower_id"
    ].to_numpy()
    early_ids = rng.choice(
        candidates, size=int(EARLY_EXIT_SHARE * len(candidates)), replace=False
    )
    panel = panel.loc[~(panel["borrower_id"].isin(early_ids) & ~first)].copy()
    eligible = (
        panel["snapshot_date"].eq(panel["recorded_default_date"])
        & panel["snapshot_date"].gt(REPORTING_DATES[0])
        & panel["snapshot_date"].lt(REPORTING_DATES[-1])
    )
    candidates = panel.index[eligible].to_numpy()
    rollover_rows = rng.choice(
        candidates, size=int(ROLLOVER_SHARE * len(candidates)), replace=False
    )
    rollover_ids = panel.loc[rollover_rows, "borrower_id"].to_numpy()
    positions = REPORTING_DATES.get_indexer(panel.loc[rollover_rows, "snapshot_date"])
    max_offset = np.minimum(HORIZON_MONTHS, N_SNAPSHOTS - 1 - positions)
    offsets = rng.integers(1, max_offset + 1)
    panel.loc[rollover_rows, "recorded_default_date"] = REPORTING_DATES.take(
        positions + offsets
    ).to_numpy(dtype="datetime64[ns]")
    panel.loc[rollover_rows, "observed_default_12m"] = 1
    truth = clean_panel.loc[
        clean_panel["snapshot_date"].eq(clean_panel["recorded_default_date"]),
        ["borrower_id", "recorded_default_date"],
    ].set_index("borrower_id")["recorded_default_date"]
    event_truth = pd.DataFrame({"borrower_id": np.arange(1, N_BORROWERS + 1)})
    event_truth["true_default_date"] = event_truth["borrower_id"].map(truth)
    event_truth["early_exit"] = event_truth["borrower_id"].isin(early_ids)
    event_truth["rollover"] = event_truth["borrower_id"].isin(rollover_ids)

    event_truth["initially_defaulted"] = event_truth["true_default_date"].eq(
        REPORTING_DATES[0]
    )

    return panel.reset_index(drop=True), event_truth


def check_reporting_anomalies(clean_panel, panel, event_truth, name):
    """Check the original notebook's detection rules against known events."""
    reporting = panel["snapshot_date"]
    default = panel["recorded_default_date"]
    months_to_default = (
        (default.dt.year - reporting.dt.year) * 12
        + default.dt.month
        - reporting.dt.month
    )
    same_day = reporting.eq(default)
    previous_default = panel.groupby("borrower_id")["recorded_default_date"].shift()
    rollover = reporting.eq(previous_default) & ~same_day
    in_default = same_day | rollover
    last = panel.groupby("borrower_id")["snapshot_date"].transform("max")
    early_exit = (
        reporting.eq(last)
        & last.lt(REPORTING_DATES[-1])
        & ~in_default
        & panel["observed_default_12m"].eq(1)
    )
    assert not panel.duplicated(["borrower_id", "snapshot_date"]).any()
    assert months_to_default.dropna().between(0, HORIZON_MONTHS).all()
    assert (
        panel["observed_default_12m"]
        .eq(months_to_default.between(1, HORIZON_MONTHS).fillna(False).astype(int))
        .all()
    )
    assert set(panel.loc[rollover, "borrower_id"]) == set(
        event_truth.loc[event_truth["rollover"], "borrower_id"]
    )
    assert set(panel.loc[early_exit, "borrower_id"]) == set(
        event_truth.loc[event_truth["early_exit"], "borrower_id"]
    )
    assert not (event_truth["early_exit"] & event_truth["rollover"]).any()
    assert (
        same_day.sum() + rollover.sum() + early_exit.sum()
        == event_truth["true_default_date"].notna().sum()
    )
    actual = event_truth.set_index("borrower_id")["true_default_date"]
    expected_in_default = reporting.eq(panel["borrower_id"].map(actual))
    assert in_default.eq(expected_in_default).all()
    assert reporting[in_default].eq(last[in_default]).all()
    # Only early-exit follow-up rows may be removed.
    early_ids = event_truth.loc[event_truth["early_exit"], "borrower_id"]
    expected = clean_panel.loc[
        ~(
            clean_panel["borrower_id"].isin(early_ids)
            & clean_panel["snapshot_date"].ne(REPORTING_DATES[0])
        )
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        panel.drop(columns=["recorded_default_date", "observed_default_12m"]),
        expected.drop(columns=["recorded_default_date", "observed_default_12m"]),
    )
    pd.testing.assert_frame_equal(
        panel.loc[~rollover].reset_index(drop=True),
        expected.loc[~rollover].reset_index(drop=True),
    )
    assert panel.loc[rollover, "recorded_default_date"].le(REPORTING_DATES[-1]).all()
    assert not (
        last.lt(REPORTING_DATES[-1]) & reporting.eq(last) & ~in_default & ~early_exit
    ).any()

    first = reporting.eq(REPORTING_DATES[0])
    pd.testing.assert_frame_equal(
        clean_panel.loc[
            clean_panel["snapshot_date"].eq(REPORTING_DATES[0])
        ].reset_index(drop=True),
        panel.loc[first].reset_index(drop=True),
    )
    print(f"\n{name} - REPORTING ANOMALIES")
    print(f"Rows: {len(panel):,}")
    print(f"Rows removed: {len(clean_panel) - len(panel):,}")
    print(f"Same-day defaults (including initial): {same_day.sum():,}")
    print(f"Rollover rows: {rollover.sum():,}")
    print(f"Early-exit borrowers: {early_exit.sum():,}")
    print(
        f"Observed 12-month defaults: {(first & ~in_default & panel['observed_default_12m'].eq(1)).sum():,}"
    )
    print("Reporting anomaly checks passed.")


def derive_miscalibrated(baseline_panel, baseline_pd):
    """Change only reported PDs, retaining all observations and outcomes."""
    unrounded_pd = expit(
        (logit(baseline_pd) - CALIBRATION_INTERCEPT) / CALIBRATION_SLOPE
    )
    model_pd = np.round(unrounded_pd, PD_DECIMALS)
    panel = baseline_panel.copy(deep=True)
    panel["pd_12m"] = model_pd[panel["rating_grade"].to_numpy() - 1]

    pd.testing.assert_frame_equal(
        baseline_panel.drop(columns="pd_12m"),
        panel.drop(columns="pd_12m"),
        check_exact=True,
    )
    assert np.all(np.diff(model_pd) > 0)
    assert np.all((model_pd > 0) & (model_pd < 1))
    assert not panel["pd_12m"].eq(baseline_panel["pd_12m"]).any()
    np.testing.assert_allclose(
        expit(CALIBRATION_INTERCEPT + CALIBRATION_SLOPE * logit(unrounded_pd)),
        baseline_pd,
        rtol=0,
        atol=1e-14,
    )
    return panel, model_pd


def build_theoretical_truth(
    baseline_true_pd, baseline_pd, miscalibrated_pd, drift_true_pd, drift_pd
):
    """Store unrounded theoretical PDs and rounded reported PDs separately."""
    frames = []
    for name, true_pd, model_pd, intercept, slope in [
        ("baseline", baseline_true_pd, baseline_pd, 0.0, 1.0),
        (
            "miscalibrated",
            baseline_true_pd,
            miscalibrated_pd,
            CALIBRATION_INTERCEPT,
            CALIBRATION_SLOPE,
        ),
        ("drift", drift_true_pd, drift_pd, 0.0, 1.0),
    ]:
        frames.append(
            pd.DataFrame(
                {
                    "scenario": name,
                    "rating_grade": np.arange(1, N_RATINGS + 1),
                    "true_pd": true_pd,
                    "model_pd": model_pd,
                    "calibration_intercept": intercept,
                    "calibration_slope": slope,
                }
            )
        )
    truth = pd.concat(frames, ignore_index=True)
    assert len(truth) == 3 * N_RATINGS
    assert not truth.duplicated(["scenario", "rating_grade"]).any()
    # Validate the model PD in the direction in which it was generated.
    true_pd = truth["true_pd"].to_numpy()
    model_pd = truth["model_pd"].to_numpy()
    intercept = truth["calibration_intercept"].to_numpy()
    slope = truth["calibration_slope"].to_numpy()
    unrounded_pd = expit((logit(true_pd) - intercept) / slope)
    np.testing.assert_array_equal(model_pd, np.round(unrounded_pd, PD_DECIMALS))
    assert np.all(np.abs(model_pd - unrounded_pd) <= 0.5 * 10**-PD_DECIMALS + 1e-14)
    assert np.all((true_pd > 0) & (true_pd < 1))
    assert np.all((model_pd > 0) & (model_pd < 1))
    return truth


def build_event_truth(event_truths):
    """Combine borrower-level truth using scenario and ID as the key."""
    truth = pd.concat(
        [
            event_truths[name].assign(scenario=name)
            for name in ("baseline", "miscalibrated", "drift")
        ],
        ignore_index=True,
    )
    truth = truth[["scenario", *event_truths["baseline"].columns]]
    assert len(truth) == 3 * N_BORROWERS
    assert not truth.duplicated(["scenario", "borrower_id"]).any()
    for name in ("baseline", "miscalibrated", "drift"):
        group = truth.loc[truth["scenario"].eq(name)]
        assert len(group) == N_BORROWERS
        assert group["initially_defaulted"].sum() == N_INITIAL_DEFAULTS
        assert not (
            group["initially_defaulted"] & (group["early_exit"] | group["rollover"])
        ).any()
    pd.testing.assert_frame_equal(
        event_truths["baseline"], event_truths["miscalibrated"], check_exact=True
    )
    return truth


def check_scenarios(panels, theoretical_truth):
    """Check PD mapping and ranking invariance on the primary cohort."""
    for name, panel in panels.items():
        mapping = theoretical_truth.loc[theoretical_truth["scenario"].eq(name)]
        expected = panel["rating_grade"].map(
            mapping.set_index("rating_grade")["model_pd"]
        )
        np.testing.assert_array_equal(panel["pd_12m"].to_numpy(), expected.to_numpy())

    pd.testing.assert_frame_equal(
        panels["baseline"].drop(columns="pd_12m"),
        panels["miscalibrated"].drop(columns="pd_12m"),
        check_exact=True,
    )
    metrics = {}
    for name in ("baseline", "miscalibrated"):
        panel = panels[name]
        primary = panel.loc[
            panel["snapshot_date"].eq(REPORTING_DATES[0])
            & ~panel["snapshot_date"].eq(panel["recorded_default_date"])
        ]
        y = primary["observed_default_12m"]
        pd_values = primary["pd_12m"]
        fpr, tpr, _ = roc_curve(y, pd_values, drop_intermediate=False)
        auc = roc_auc_score(y, pd_values)
        metrics[name] = np.array(
            [auc, 2 * auc - 1, np.max(tpr - fpr), average_precision_score(y, pd_values)]
        )
        print(f"\n{name.upper()} - PRIMARY COHORT")
        print(f"Observed defaults: {y.sum():,}")
        print(f"Expected defaults: {pd_values.sum():.2f}")
        print(f"Mean PD: {pd_values.mean():.2%}")
        print(f"AUC / Gini / KS / AP: {metrics[name].round(6)}")
    np.testing.assert_allclose(
        metrics["baseline"], metrics["miscalibrated"], atol=1e-14, rtol=0
    )
    print("Scenario checks passed.")


def export_and_verify_csv(frame, path):
    """Write ISO dates and verify exact round-trip values and logical types."""
    frame.to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")

    date_columns = frame.select_dtypes(include=["datetime"]).columns.tolist()
    float_columns = frame.select_dtypes(include=["floating"]).columns.tolist()
    dtypes = {
        column: dtype
        for column, dtype in frame.dtypes.items()
        if column not in date_columns and column not in float_columns
    }
    # Python float preserves round-trip precision without deprecated float_precision.
    restored = pd.read_csv(
        path,
        dtype=dtypes,
        converters={column: float for column in float_columns},
    )
    for column in date_columns:
        assert restored[column].dropna().str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
        restored[column] = pd.to_datetime(
            restored[column], format="%Y-%m-%d", errors="raise"
        ).astype(frame[column].dtype)

    pd.testing.assert_frame_equal(frame, restored, check_exact=True)
    print(f"{path.name}: {len(restored):,} rows - round-trip passed.")


if __name__ == "__main__":
    monthly_default = calibrate_monthly_default(TARGET_PD)
    baseline_matrix = build_transition_matrix(monthly_default)
    drift_matrix = build_transition_matrix(monthly_default, downgrade=0.075)
    baseline_true_pd = theoretical_pd(baseline_matrix)
    drift_true_pd = theoretical_pd(drift_matrix)
    np.testing.assert_allclose(baseline_true_pd, TARGET_PD, atol=1e-10, rtol=0)
    baseline_pd = TARGET_PD.copy()
    drift_pd = np.round(drift_true_pd, PD_DECIMALS)
    assert INITIAL_COUNTS.sum() + N_INITIAL_DEFAULTS == N_BORROWERS
    assert np.all(INITIAL_COUNTS * baseline_pd >= 20 - 1e-9)
    assert np.all(np.diff(baseline_pd) > 0)
    assert np.all(np.diff(drift_pd) > 0)
    assert np.all(drift_pd >= baseline_pd)
    profile = pd.DataFrame(
        {
            "Rating": np.arange(1, N_RATINGS + 1),
            "Borrowers": INITIAL_COUNTS,
            "Baseline PD (%)": 100 * baseline_pd,
            "Expected defaults": INITIAL_COUNTS * baseline_pd,
            "Drift PD (%)": 100 * drift_pd,
        }
    )
    print(profile.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nEligible borrowers: {INITIAL_COUNTS.sum():,}")
    print(f"Initially defaulted: {N_INITIAL_DEFAULTS:,}")
    print(f"Expected baseline defaults: {INITIAL_COUNTS @ baseline_pd:.2f}")
    print(f"Expected drift defaults: {INITIAL_COUNTS @ drift_pd:.2f}")
    print("Design checks passed.")
    (
        initial_seed,
        baseline_seed,
        drift_seed,
        baseline_anomaly_seed,
        drift_anomaly_seed,
    ) = np.random.SeedSequence(SEED).spawn(5)
    initial_states = np.concatenate(
        [
            np.repeat(np.arange(N_RATINGS), INITIAL_COUNTS),
            np.full(N_INITIAL_DEFAULTS, DEFAULT_STATE),
        ]
    )
    initial_states = np.random.default_rng(initial_seed).permutation(initial_states)
    panels = {}
    event_truths = {}
    for name, matrix, seed, anomaly_seed in [
        ("BASELINE", baseline_matrix, baseline_seed, baseline_anomaly_seed),
        ("DRIFT", drift_matrix, drift_seed, drift_anomaly_seed),
    ]:
        states = simulate_trajectories(
            matrix, initial_states, np.random.default_rng(seed)
        )
        clean = to_panel(states, baseline_pd if name == "BASELINE" else drift_pd)
        check_clean_panel(clean, name)
        panel, truth = apply_reporting_anomalies(
            clean, np.random.default_rng(anomaly_seed)
        )
        check_reporting_anomalies(clean, panel, truth, name)
        panel2, truth2 = apply_reporting_anomalies(
            clean, np.random.default_rng(anomaly_seed)
        )
        pd.testing.assert_frame_equal(panel, panel2)
        pd.testing.assert_frame_equal(truth, truth2)
        print("Repeat identical.")
        panels[name.lower()] = panel
        event_truths[name.lower()] = truth

    panels["miscalibrated"], miscalibrated_pd = derive_miscalibrated(
        panels["baseline"], baseline_true_pd
    )
    event_truths["miscalibrated"] = event_truths["baseline"].copy(deep=True)
    theoretical_truth = build_theoretical_truth(
        baseline_true_pd, baseline_pd, miscalibrated_pd, drift_true_pd, drift_pd
    )
    event_truth = build_event_truth(event_truths)
    check_scenarios(panels, theoretical_truth)

    # Export next to this script, independent of the current working directory.
    output_dir = Path(__file__).resolve().parent
    print("\nCSV EXPORT AND ROUND-TRIP CHECKS")
    for name in ("baseline", "miscalibrated", "drift"):
        export_and_verify_csv(panels[name], output_dir / f"synthetic_{name}.csv")
    export_and_verify_csv(theoretical_truth, output_dir / "synthetic_truth.csv")
    export_and_verify_csv(event_truth, output_dir / "synthetic_event_truth.csv")
    print("All CSV round-trip checks passed.")
