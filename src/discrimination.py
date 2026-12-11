"""Evaluate the discriminatory power of borrower-level default predictions."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _validate_inputs(y_true, predicted_pd) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned binary outcomes and strictly interior, finite PDs."""
    y = np.asarray(y_true)
    scores = np.asarray(predicted_pd)

    if y.ndim != 1 or scores.ndim != 1 or y.size != scores.size or y.size == 0:
        raise ValueError(
            "Outcomes and PDs must be nonempty 1-D arrays of equal length."
        )
    if y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
        raise ValueError("Outcomes must contain only binary values (0 and 1).")
    if np.unique(y).size != 2:
        raise ValueError("Both default and non-default outcomes must be present.")
    if scores.dtype.kind not in "iuf":
        raise ValueError("PDs must contain real numeric values.")
    scores = scores.astype(float, copy=False)
    if not np.isfinite(scores).all() or not ((scores > 0) & (scores < 1)).all():
        raise ValueError("PDs must be finite and strictly between zero and one.")
    return y.astype(int, copy=False), scores


def compute_discrimination(
    y_true, predicted_pd
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return rank metrics and complete ROC and precision-recall curves.

    KS is the maximum of TPR - FPR, with higher PDs indicating higher risk.
    Ties are resolved by selecting the highest maximizing score threshold.
    If KS is zero, no useful positive-separation cutoff exists and the cutoff
    is None. The cutoff is an in-sample diagnostic, not a decision policy.
    """
    y, scores = _validate_inputs(y_true, predicted_pd)
    fpr, tpr, roc_thresholds = roc_curve(y, scores, drop_intermediate=False)
    auc = roc_auc_score(y, scores)
    # Compare integer numerators so mathematical ties are not broken by
    # floating-point subtraction. ROC thresholds are in descending order.
    n_defaults = int(y.sum())
    n_nondefaults = len(y) - n_defaults
    tp = np.rint(tpr * n_defaults).astype(np.int64)
    fp = np.rint(fpr * n_nondefaults).astype(np.int64)
    ks_numerators = tp * n_nondefaults - fp * n_defaults
    ks_index = int(np.argmax(ks_numerators))
    ks = float(ks_numerators[ks_index] / (n_defaults * n_nondefaults))
    cutoff = float(roc_thresholds[ks_index]) if ks > 0 else None

    precision, recall, pr_thresholds = precision_recall_curve(y, scores)
    metrics = {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks,
        "ks_threshold": cutoff,
        "average_precision": float(average_precision_score(y, scores)),
        "default_prevalence": float(y.mean()),
    }
    roc = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_thresholds})
    # The final precision-recall point has no corresponding score threshold.
    pr = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "threshold": np.append(pr_thresholds, np.nan),
        }
    )
    return metrics, roc, pr


def bootstrap_auc_ci(
    y_true, predicted_pd, n_resamples: int = 1000, seed: int = 2026
) -> tuple[float, float]:
    """Estimate a 95% percentile bootstrap interval for ROC AUC.

    Resample borrowers with replacement within each outcome class, preserving
    the observed class counts. The interval assumes independent observations
    and is intended for a single cohort with one observation per borrower.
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

    rng = np.random.default_rng(seed)
    default_indices = np.flatnonzero(y == 1)
    nondefault_indices = np.flatnonzero(y == 0)
    bootstrap_auc = np.empty(n_resamples)

    for iteration in range(n_resamples):
        sampled_indices = np.concatenate(
            [
                rng.choice(default_indices, size=len(default_indices), replace=True),
                rng.choice(
                    nondefault_indices, size=len(nondefault_indices), replace=True
                ),
            ]
        )
        bootstrap_auc[iteration] = roc_auc_score(
            y[sampled_indices], scores[sampled_indices]
        )

    low, high = np.quantile(bootstrap_auc, [0.025, 0.975])
    return float(low), float(high)


def classification_diagnostics(
    y_true, predicted_pd, cutoff: float | None
) -> dict | None:
    """Return in-sample classification diagnostics at a specified PD cutoff.

    None indicates that no useful KS cutoff was found; diagnostics are then
    unavailable rather than evaluated at an artificial infinite threshold.
    For a finite cutoff, zero precision and F1 are used when undefined due
    to the absence of predicted positives, following scikit-learn's
    zero_division=0 convention.
    """
    y, scores = _validate_inputs(y_true, predicted_pd)
    if cutoff is None:
        return None
    if (
        isinstance(cutoff, (bool, np.bool_))
        or not isinstance(cutoff, (int, float, np.integer, np.floating))
        or not np.isfinite(cutoff)
        or not 0 <= cutoff <= 1
    ):
        raise ValueError("cutoff must be None or a finite number between zero and one.")

    classified_high_risk = (scores >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, classified_high_risk, labels=[0, 1]).ravel()
    return {
        "cutoff": float(cutoff),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y, classified_high_risk, zero_division=0)),
        "recall": float(recall_score(y, classified_high_risk, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, classified_high_risk, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, classified_high_risk)),
    }


def threshold_diagnostics(y_true, predicted_pd) -> pd.DataFrame:
    """Evaluate classification counts and rates at each distinct PD cutoff.

    Cutoffs are observed score values in ascending order. This diagnostic
    table is intended for rating-scale PDs, not for selecting a lending policy.
    """
    y, scores = _validate_inputs(y_true, predicted_pd)
    rows = []
    for cutoff in np.sort(np.unique(scores)):
        predicted_high = (scores >= cutoff).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predicted_high, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)
        rows.append(
            {
                "PD cutoff": float(cutoff),
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
                "Recall (TPR)": float(tpr),
                "FPR": float(fpr),
                "TPR - FPR": float(tpr - fpr),
                "Precision": float(tp / (tp + fp)),
            }
        )
    return pd.DataFrame(rows)
