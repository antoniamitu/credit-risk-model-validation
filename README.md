# Credit Risk Model Validation

[![CI](https://github.com/antoniamitu/credit-risk-model-validation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/antoniamitu/credit-risk-model-validation/actions/workflows/ci.yml)

*A comparative backtest of 12-month probability of default (PD) forecasts*

**Can a credit risk model rank borrowers correctly while getting their probabilities of default wrong?**

I designed three synthetic credit risk scenarios to test whether standard PD validation methods can distinguish poor calibration from changes in the portfolio. The underlying risk dynamics and calibration parameters are known by design. The analysis uses tested Python modules and a Jupyter notebook to examine discrimination, calibration and stability.

**Stack:** Python 3.12 · pandas · NumPy · SciPy · scikit-learn · Matplotlib · pytest · Jupyter

[Full analysis notebook](notebooks/credit_risk_validation.ipynb) · [Synthetic data documentation](data/README.md)

## Results at a glance

Each scenario starts with 9 800 performing borrowers. The results below come from a fixed-seed simulation.

| Metric | Baseline | Miscalibrated | Drift |
|:--|--:|--:|--:|
| ROC AUC | 0.837 | 0.837 | 0.828 |
| Observed / expected defaults | 394 / 405.9 | 394 / 92.1 | 464 / 456.0 |
| O/E ratio | 0.97 | 4.28 | 1.02 |
| Calibration slope (95% bootstrap CI) | 0.96 (0.89-1.05) | 0.63 (0.58-0.68) | 0.99 (0.92-1.08) |
| Final rating PSI (23 months after reference) | 0.071 | 0.071 | 0.551 |
| Downgraded within 12 months (observed survivors) | 22.52% | 22.52% | 54.35% |

- **Miscalibration:** Baseline and Miscalibrated rank borrowers identically (AUC 0.837), but the miscalibrated model expects 92.1 defaults against 394 observed. The observed count is more than four times the expected count. The estimated calibration slope of 0.63 (95% bootstrap CI 0.58-0.68) is close to the imposed value of 0.65, which falls within the interval.
- **Portfolio drift:** the share of downgrades among observed survivors more than doubles, from 22.52% in Baseline to 54.35% in Drift. The final PSI reaches 0.551. Expected and observed defaults remain close (456 versus 464) because the PDs reflect the new transition dynamics. Even so, monthly AUC falls from 0.828 in January to 0.806 in December 2023.

Checking AUC alone would miss the PD underprediction. Checking aggregate calibration alone would miss the shift in the Drift portfolio.

![ROC curves and observed versus expected defaults across the three scenarios](figures/validation_summary.png)

*Baseline and Miscalibrated share the same ROC curve despite very different PD calibration.*

## Simulation design

The simulation starts with 10 000 borrowers, including 200 already in default, and covers 24 monthly snapshots from January 2023 to December 2024. A discrete-time Markov chain models migration between ten performing rating grades and an absorbing default state. The theoretical 12-month PD for each grade is obtained by raising the monthly transition matrix to the twelfth power.

| Scenario | Design |
|:--|:--|
| Baseline | PDs reflect the baseline rating transition dynamics. |
| Miscalibrated | A strictly monotonic transformation changes the baseline PDs without changing borrower histories, default outcomes or risk ranking. |
| Drift | Monthly downgrade probabilities increase from 2.5% to 7.5%. PDs are recalculated to reflect the new transition dynamics. |

The generator produces three borrower-month panels and two ground-truth tables, with 710 160 rows in total. All data are synthetic. The ground-truth tables record the theoretical PDs and simulated borrower events. They are used to verify the simulation and validation results, not as inputs to the primary analysis.

## Validation methodology

The primary backtest uses one observation per performing borrower at the first reporting date. Monthly cohorts are then used to examine how performance and the rating distribution change over time.

| Area | Methods |
|:--|:--|
| Data quality | Schema checks, outcome-window validation, borrower eligibility and reporting consistency. |
| Discrimination | ROC AUC, Gini coefficient, directional KS, average precision, stratified bootstrap confidence intervals for AUC and in-sample classification diagnostics. |
| Calibration | Observed and expected defaults at portfolio and rating-grade levels, Wilson intervals, a portfolio Z-test, exact binomial tests with Bonferroni correction, logistic calibration intercept and slope, bootstrap slope intervals, Brier score and log loss. |
| Stability | Monthly discrimination and calibration, population stability index (PSI) and 12-month rating migration conditional on observed survival. |

## Repository structure

```text
credit-risk-model-validation/
├── data/           # Synthetic data generator and documentation
├── figures/        # Summary figure and generation script
├── notebooks/      # Analysis, visualizations and interpretation
├── src/            # Reusable validation modules
├── tests/          # Unit and scenario integration tests
├── requirements.txt
├── pytest.ini
├── README.md
└── LICENSE
```

## Reproduce the analysis

Use Python 3.12 (tested with Python 3.12.11). From the repository root, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS, use `source .venv/bin/activate` instead to activate the environment.

Install the dependencies, run the tests and launch Jupyter:

```bash
python -m pip install -r requirements.txt
python -m pytest -W error -q
python -m jupyter notebook
```

The tests generate all five CSV files if any are missing. To regenerate them explicitly, run `python -W error data/generate_synthetic_panel.py`.

Open [`notebooks/credit_risk_validation.ipynb`](notebooks/credit_risk_validation.ipynb) and run all cells. The data generator uses seed 42. The notebook uses seed 2026 for bootstrap resampling. Generated CSV files are excluded from version control.

To regenerate the README figure from the same primary cohorts and validation functions, run `python -m figures.generate_summary` from the repository root after generating the data.

## Testing and reproducibility

The suite contains 320 automated tests. Key results are checked against independent calculations, including AUC from pairwise comparisons and the bootstrap calibration slope interval from a separate solver for the likelihood score equations. The integration tests also reconcile the synthetic scenarios with the simulation ground truth. Other checks cover invalid inputs, boundary conditions, numerical reference values and the invariance of rank-based metrics under the monotonic PD transformation.

## Limitations

- Borrower trajectories are simulated independently, without a common macroeconomic risk factor or correlated defaults.
- Drift assumes that the model PDs are adapted to the new risk dynamics. It does not test the effect of applying an unchanged model to a shifted portfolio.
- Monthly backtesting cohorts overlap. Rating migration results cover only borrowers observed and performing at both dates.
- Classification thresholds and logistic calibration diagnostics are evaluated in-sample.
- This is a statistical validation case study using synthetic data, not a full regulatory model review.

The [notebook](notebooks/credit_risk_validation.ipynb) discusses these limitations, statistical assumptions, economic implications and methodological references in more detail.

## License

[MIT License](LICENSE)
