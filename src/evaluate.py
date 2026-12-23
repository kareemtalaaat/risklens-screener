"""Cost threshold, calibration, fairness, segment errors and explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)

from src.config import AGE_BAND, COST_FN, COST_FP, ID, SEX, SEED, TARGET


def expected_cost(y_true: np.ndarray, proba: np.ndarray, threshold: float,
                  cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    cost = fn * cost_fn + fp * cost_fp
    return {"threshold": float(threshold), "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "tn": int(tn), "cost_units": float(cost),
            "cost_per_account": float(cost / len(y_true)),
            "share_reviewed": float((tp + fp) / len(y_true))}


def scan_thresholds(y_true: np.ndarray, proba: np.ndarray, cost_fn: float = COST_FN,
                    cost_fp: float = COST_FP) -> pd.DataFrame:
    grid = np.round(np.arange(0.01, 0.951, 0.01), 2)
    return pd.DataFrame([expected_cost(y_true, proba, t, cost_fn, cost_fp) for t in grid])


def best_threshold(y_true: np.ndarray, proba: np.ndarray, cost_fn: float = COST_FN,
                   cost_fp: float = COST_FP) -> tuple[float, pd.DataFrame]:
    table = scan_thresholds(y_true, proba, cost_fn, cost_fp)
    best = table.loc[table["cost_units"].idxmin()]
    return float(best["threshold"]), table


def reference_costs(y_true: np.ndarray, cost_fn: float = COST_FN,
                    cost_fp: float = COST_FP) -> dict:
    n_default = int(y_true.sum())
    n_paid = int(len(y_true) - n_default)
    return {"review_nobody_units": float(n_default * cost_fn),
            "review_everybody_units": float(n_paid * cost_fp),
            "n_defaults": n_default, "n_paid": n_paid}


def reliability(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y, proba, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean_pred, "fraction_positive": frac_pos})


def calibration_decision(val_proba: np.ndarray, val_y: np.ndarray) -> dict:
    """Isotonic calibration, judged out of sample: fitted on the first half of validation, scored on the second."""
    half = len(val_y) // 2
    fit_proba, fit_y = val_proba[:half], val_y[:half]
    check_proba, check_y = val_proba[half:], val_y[half:]
    iso_check = IsotonicRegression(out_of_bounds="clip").fit(fit_proba, fit_y)
    raw = brier_score_loss(check_y, check_proba)
    calibrated = brier_score_loss(check_y, iso_check.predict(check_proba))
    iso_full = IsotonicRegression(out_of_bounds="clip").fit(val_proba, val_y)
    return {"brier_uncalibrated": float(raw), "brier_isotonic": float(calibrated),
            "brier_gain_out_of_sample": float(raw - calibrated),
            "use_calibration": bool(calibrated < raw), "isotonic": iso_full,
            "isotonic_check": iso_check, "fit_rows": int(half),
            "check_rows": int(len(val_y) - half),
            "check_proba": check_proba, "check_y": check_y}


def group_table(df: pd.DataFrame, proba: np.ndarray, threshold: float,
                column: str) -> pd.DataFrame:
    frame = df[[column, TARGET]].copy()
    frame["proba"] = proba
    frame["selected"] = (frame["proba"] >= threshold).astype(int)
    rows = []
    for group, g in frame.groupby(column, observed=True):
        tp = int(((g["selected"] == 1) & (g[TARGET] == 1)).sum())
        fn = int(((g["selected"] == 0) & (g[TARGET] == 1)).sum())
        fp = int(((g["selected"] == 1) & (g[TARGET] == 0)).sum())
        tn = int(((g["selected"] == 0) & (g[TARGET] == 0)).sum())
        rows.append({
            column: str(group), "n": int(len(g)),
            "base_rate": float(g[TARGET].mean()),
            "selection_rate": float(g["selected"].mean()),
            "tpr": tp / (tp + fn) if (tp + fn) else np.nan,
            "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
            "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        })
    return pd.DataFrame(rows).sort_values(column).reset_index(drop=True)


def fairness_gaps(table: pd.DataFrame) -> dict:
    return {
        "demographic_parity_difference": float(
            table["selection_rate"].max() - table["selection_rate"].min()),
        "disparate_impact_ratio": float(
            table["selection_rate"].min() / table["selection_rate"].max()),
        "equal_opportunity_difference": float(table["tpr"].max() - table["tpr"].min()),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = SEED,
                 alpha: float = 0.05) -> tuple[float, float]:
    if len(values) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def segment_analysis(df: pd.DataFrame, proba: np.ndarray, threshold: float,
                     segment: str) -> pd.DataFrame:
    """n, default rate, error rate, recall and precision per segment, with bootstrap CIs. Intervals are bootstrapped inside their own denominator: recall among actual defaulters, precision among accounts reviewed."""
    frame = df.copy()
    frame["proba"] = proba
    frame["pred"] = (frame["proba"] >= threshold).astype(int)
    frame["error"] = (frame["pred"] != frame[TARGET]).astype(int)
    rows = []
    for name, g in frame.groupby(segment, observed=True):
        actual = g[g[TARGET] == 1]
        called = g[g["pred"] == 1]
        rec_lo, rec_hi = (bootstrap_ci((actual["pred"] == 1).astype(float).to_numpy())
                          if len(actual) else (np.nan, np.nan))
        prec_lo, prec_hi = (bootstrap_ci((called[TARGET] == 1).astype(float).to_numpy())
                            if len(called) else (np.nan, np.nan))
        tp = int(((g["pred"] == 1) & (g[TARGET] == 1)).sum())
        fp = int(((g["pred"] == 1) & (g[TARGET] == 0)).sum())
        rows.append({
            "segment_type": segment, "segment": str(name), "n": int(len(g)),
            "default_rate": float(g[TARGET].mean()),
            "error_rate": float(g["error"].mean()),
            "recall": tp / max(int(g[TARGET].sum()), 1),
            "precision": tp / max(tp + fp, 1),
            "recall_ci_low": rec_lo, "recall_ci_high": rec_hi,
            "precision_ci_low": prec_lo, "precision_ci_high": prec_hi,
            "small_segment": bool(len(g) < 100),
        })
    return pd.DataFrame(rows).sort_values("error_rate", ascending=False).reset_index(drop=True)


def test_metrics(y_test: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    cost = fn * COST_FN + fp * COST_FP
    return {
        "pr_auc": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "expected_cost_units": float(cost),
        "cost_per_account": float(cost / len(y_test)),
        "n_reviewed": int(pred.sum()),
        "share_reviewed": float(pred.mean()),
        "base_rate": float(np.mean(y_test)),
    }


def permutation_table(pipe, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Permutation importance on the test set, scored by PR-AUC."""
    result = permutation_importance(pipe, X, y, scoring="average_precision",
                                    n_repeats=3, random_state=SEED, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns,
                          "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))
