# Synthetic Credit Risk Data

## Overview

This project uses fully synthetic borrower-level panel data
for statistical credit risk model validation.

No proprietary, confidential or real customer data are used.

The simulation separates probability miscalibration from
changes in portfolio risk dynamics and composition.

## Simulation Design

- Initial borrowers: 10,000
- Initially defaulted borrowers: 200
- Initially eligible borrowers: 9,800
- Reporting frequency: Monthly
- Observation period: January 2023 to December 2024
- Planned reporting snapshots: 24
- Prediction horizon: 12 calendar months
- Rating scale: 1 to 10
- Random seed: 42
- Portfolio structure: Closed cohort

Higher rating numbers represent higher credit risk.

The primary validation sample contains one observation
per eligible borrower at the initial reporting snapshot.

Subsequent snapshots are used for descriptive temporal
robustness and portfolio stability analyses.

## Statistical Framework

Borrower trajectories follow a discrete-time Markov chain
with ten performing rating states and one absorbing
default state.

The theoretical 12-month PD for each performing rating
is obtained from the default column of the monthly
transition matrix raised to the twelfth power.

Monthly default probabilities are calibrated numerically
using bounded least-squares optimization to reproduce
predefined annual baseline PD targets.

The initial rating distribution is designed to provide
approximately 20 or more expected defaults per rating
in the primary validation cohort.

Reporting anomalies are introduced separately from
the underlying stochastic default process.

Model-reported PDs use up to six decimal places as a
simulation design convention. Baseline model PDs equal the
annual targets exactly. Drift and Miscalibrated model PDs
are rounded to six decimal places, with an absolute rounding
error of at most 0.0000005, apart from floating-point noise.
The theoretical PDs in the ground truth retain full numerical
precision. The precision convention is not a universal
banking reporting requirement.

## Data Dictionary

| Column | Description |
|---|---|
| borrower_id | Unique synthetic borrower identifier |
| snapshot_date | Month-end reporting date |
| recorded_default_date | Recorded default date, populated only within the current or next 12 monthly snapshots |
| observed_default_12m | Binary indicator of a recorded subsequent default within 12 months |
| rating_grade | Ordinal credit risk rating |
| pd_12m | Model-predicted 12-month probability of default |

The default date is recorded retrospectively for outcome
construction and is not an input to the prediction model.

Restricting recorded default dates to the reporting horizon
is a dataset design convention, not a universal banking
reporting requirement.

## Scenarios

### Baseline

A theoretically calibrated model with normal stochastic
rating migration.

Model PDs equal the predefined annual targets, which the
transition matrix reproduces to numerical precision.

### Miscalibrated

Derived directly from the baseline dataset.

Borrower trajectories, rating migrations, reporting anomalies
and default outcomes remain identical.

Before rounding, model-reported PDs are derived from:

logit(true_pd) = 0.40 + 0.65 * logit(model_pd)

The rounded transformation preserves ordinal risk ranking
for all ten grades.

### Drift

A separate simulation with increased monthly downgrade
probabilities.

Model PDs are recalculated using the scenario-specific
transition matrix and rounded to six decimal places,
preserving theoretical calibration up to rounding error.

## Theoretical Calibration Parameters

| Parameter | Baseline | Miscalibrated | Drift |
|---|---:|---:|---:|
| Calibration intercept | 0.00 | 0.40 | 0.00 |
| Calibration slope | 1.00 | 0.65 | 1.00 |

These parameters describe the theoretical relationship
before rounding. Estimated parameters may differ because of
finite-sample variability and the small reporting-rounding error.

## Borrower Lifecycle

The simulation includes:

- Performing borrower observations.
- Rating upgrades and downgrades.
- Initially defaulted borrowers.
- Permanent exits following default.
- Default-date rollover anomalies.
- Early exits with recorded future default events.
- Default-related survivor selection.

Default-month observations retain the last performing
rating and its associated model PD.

Initially defaulted borrowers are assigned rating 10
and the corresponding model PD.

These defaulted observations are excluded from the
performing validation sample.

Default-date rollover is a controlled reporting anomaly,
not a simulated regulatory cure or re-default mechanism.

Early-exit anomalies are introduced for approximately 5% of
borrowers with an observed default within the first 12 months.
Only their initial observation is retained, including the
retrospectively recorded future default date.

Default-date rollover anomalies are introduced for approximately
20% of eligible subsequent default-month observations,
excluding early-exit borrowers. The terminal recorded default
date is moved forward by 1 to 12 monthly snapshots, subject
to the observation-period cutoff. Counts are rounded down
when selecting anomaly samples.

These proportions are controlled simulation parameters,
not empirical estimates of banking reporting errors.

Anomalies do not alter the underlying default process
or the initial validation cohort.

Rollover anomalies are not applied to defaults occurring
at the final reporting snapshot, since no subsequent
reporting date is available within the observation period.

## Right-Censoring and Eligibility

The raw default indicator is binary.

A recorded subsequent default within the target horizon
is assigned a value of 1.

If no qualifying default is recorded within the available
follow-up period, the indicator is assigned a value of 0.

A zero in an incomplete outcome window does not establish
the absence of default over the full prediction horizon.

The validation methodology identifies and excludes
incomplete outcome windows and observations already
in default.

The prediction horizon includes the next 12 monthly
reporting snapshots, excluding the current observation.

The last complete reporting snapshot is December 2023.
Calendar-month horizons are used rather than a fixed 365-day
interval, so 12-month windows spanning a leap day are retained.

## Ground Truth

Theoretical and event-level ground truth are stored
separately from the main validation datasets.

The ground truth files support verification of:

- True and model-reported probabilities of default.
- Theoretical calibration parameters.
- Actual simulated default events.
- Borrower-level default and anomaly status.
- Initially defaulted borrower identification.
- Intentionally introduced reporting anomalies.
- Early exits.

Ground truth is not used as an input to the primary
validation analysis.

The theoretical ground truth has 30 rows, keyed by scenario
and rating_grade. The event ground truth has 30,000 rows, keyed
by scenario and borrower_id. Baseline and Miscalibrated share
identical underlying borrower events and reporting anomalies.
A missing true_default_date indicates that no default was
observed during the simulated observation period, not that
the borrower can never default.

## Limitations

The simulation uses simplified and time-homogeneous
Markov rating dynamics within each scenario.

The Drift scenario assumes that model PDs are adapted
to the changed risk dynamics.

It does not represent an outdated model applied to a
changed credit risk environment, which could introduce
both population instability and miscalibration.

Expected default counts are not guaranteed realized
default counts.

Borrower trajectories are simulated independently,
without a common systematic or macroeconomic risk factor.

Consequently, the simulation does not capture default
correlation, which can affect the statistical significance
of calibration tests in real credit portfolios.

The Drift scenario applies deliberately strong monthly
downgrade pressure to make population instability
clearly detectable.

The Baseline scenario is not assumed to be stationary.
Natural rating migration and default-related survivor
selection may generate non-zero PSI values.

Default is the only exit mechanism in the underlying
borrower simulation.

Prepayment, contractual maturity and other forms of
non-default attrition are not simulated.

Controlled early exits are introduced separately as
observation-level reporting anomalies.

Consequently, the underlying survivor selection
mechanism is entirely default-driven.

In these synthetic panels, early exits correspond to genuinely
performing borrowers who subsequently default. Excluding them
in a sensitivity analysis removes real defaults and lowers the
observed initial-cohort default rate. This exclusion is not a
data-cleaning correction. The generator does not inject initial
rollovers without a prior observation, which would contaminate
the initial eligible cohort.

The simulation is an educational validation case study,
not a production or regulatory credit risk model.

## Generated Files

| File | Rows | Grain | Columns |
|---|---:|---|---|
| synthetic_baseline.csv | 227,304 | borrower x month | borrower_id, snapshot_date, recorded_default_date, observed_default_12m, rating_grade, pd_12m |
| synthetic_miscalibrated.csv | 227,304 | borrower x month | same as baseline; only pd_12m differs |
| synthetic_drift.csv | 225,522 | borrower x month | same as baseline |
| synthetic_truth.csv | 30 | scenario x rating | scenario, rating_grade, true_pd, model_pd, calibration_intercept, calibration_slope |
| synthetic_event_truth.csv | 30,000 | scenario x borrower | scenario, borrower_id, true_default_date, early_exit, rollover, initially_defaulted |

Dates use the ISO format YYYY-MM-DD. Missing default dates
are written as empty cells. In the event truth file,
true_default_date is the actual simulated default date,
before any reporting anomaly.

The generated CSV files are intended to be excluded from
version control via the repository's .gitignore.

## Reproducing the Data

From the project root:

    python data/generate_synthetic_panel.py

The script writes the five files next to itself, independently
of the working directory. With seed 42 and the same dependency
versions, the row counts and generated data are reproducible.
For strict verification, run:

    python -W error data/generate_synthetic_panel.py

The three panel files and the event truth file are byte-identical
across Windows and Linux in the tested environments.

Full-precision true_pd values in synthetic_truth.csv may differ
in the last floating-point digits across platforms and numerical
library versions. The maximum absolute difference observed
between the tested environments was on the order of 1e-16.

Reported model PDs and all panel data are unaffected.

## Built-in Generator Checks

The script stops with an error if any of the following fails:

- The baseline Markov matrix reproduces the annual PD targets.
- Each rating has at least 20 expected defaults in the
  baseline primary cohort.
- Model PDs follow the theoretical scenario-specific mapping
  and the specified rounding convention.
- Panels contain no duplicate borrower-month rows, and
  observed_default_12m matches the recorded default dates.
- The default-eligibility rules of the validation
  methodology identify exactly the injected rollover and
  early-exit anomalies, with no false positives.
- The initial validation cohort is identical before and
  after anomaly injection.
- Anomaly injection is reproducible, and the total observed
  simulated default events reconcile with the event truth.
- Baseline and Miscalibrated differ only in the pd_12m column,
  and AUC, Gini, KS and average precision are identical
  for both.
- The two ground truth tables have unique composite keys.
- Every exported CSV is read back with explicit type handling
  and matches the in-memory data exactly.
