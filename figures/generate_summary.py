"""Reproduce the README figure from the synthetic primary cohorts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.calibration import compute_portfolio_calibration
from src.data_validation import (
    analyze_panel_mechanics,
    load_panel,
    select_primary_cohort,
)
from src.discrimination import compute_discrimination

SCENARIOS = {
    "Baseline": "baseline",
    "Miscalibrated": "miscalibrated",
    "Drift": "drift",
}


def main():
    """Calculate the notebook's primary-cohort diagnostics and save the figure."""
    root = Path(__file__).resolve().parents[1]
    results = {}
    for name, key in SCENARIOS.items():
        panel = load_panel(root / "data" / f"synthetic_{key}.csv")
        _, early_ids = analyze_panel_mechanics(panel)
        cohort = select_primary_cohort(panel, early_ids)
        y = cohort["observed_default_12m"].to_numpy()
        pd_hat = cohort["pd_12m"].to_numpy()
        metrics, roc, _ = compute_discrimination(y, pd_hat)
        portfolio = compute_portfolio_calibration(y, pd_hat)
        results[name] = (metrics, roc, portfolio)

    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.18,
        }
    )
    fig, (ax_roc, ax_cal) = plt.subplots(
        1, 2, figsize=(11.8, 4.7), layout="constrained"
    )
    colors = {"Baseline": "#176B87", "Miscalibrated": "#BC6932", "Drift": "#7962A8"}
    for name, (metrics, roc, _) in results.items():
        ax_roc.plot(
            roc["fpr"],
            roc["tpr"],
            color=colors[name],
            linestyle="--" if name == "Miscalibrated" else "-",
            linewidth=2.2 if name != "Baseline" else 3.2,
            label=f"{name} (AUC {metrics['auc']:.3f})",
        )
    ax_roc.plot([0, 1], [0, 1], color="0.55", ls=":", label="Random ranking")
    ax_roc.set(
        title="Discrimination | ROC curves",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1.02),
        ylim=(0, 1.02),
        xticks=np.linspace(0, 1, 6),
        yticks=np.linspace(0, 1, 6),
    )
    ax_roc.legend(loc="lower right", fontsize=9, frameon=False)

    names = list(results)
    x = np.arange(len(names))
    width = 0.34
    expected = [results[name][2]["expected_defaults"] for name in names]
    observed = [results[name][2]["observed_defaults"] for name in names]
    expected_bars = ax_cal.bar(
        x - width / 2, expected, width, color="#A8B3C1", label="Expected"
    )
    observed_bars = ax_cal.bar(
        x + width / 2, observed, width, color="#176B87", label="Observed"
    )
    ax_cal.bar_label(expected_bars, fmt="%.1f", padding=4, fontsize=10)
    ax_cal.bar_label(observed_bars, fmt="%d", padding=4, fontsize=10)
    ax_cal.set(
        title="Calibration | Observed vs. expected defaults",
        ylabel="Number of defaults",
        xticks=x,
        xticklabels=names,
        ylim=(0, 540),
    )
    ax_cal.grid(axis="x", visible=False)
    ax_cal.legend(loc="upper left", ncol=2, fontsize=9, frameon=False)
    fig.savefig(root / "figures" / "validation_summary.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
