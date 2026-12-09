"""Evaluation metrics for surrogate accuracy, calibration, and cryptographic false-safe risk."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, MaxAE, R2, and signed bias."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    max_ae = float(np.max(abs_err))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "rmse": rmse,
        "mae": mae,
        "max_ae": max_ae,
        "bias": bias,
        "r2": float(r2),
    }


def false_safe_metrics(
    true_sec: np.ndarray,
    true_log2_dfp: np.ndarray,
    pred_sec: np.ndarray,
    pred_log2_dfp: np.ndarray,
    lambda_min: float = 128.0,
    max_log2_dfp: float = -128.0,
    pred_sec_std: Optional[np.ndarray] = None,
    pred_dfp_std: Optional[np.ndarray] = None,
    safety_z: float = 0.0,
) -> Dict[str, float]:
    """Compute false-safe rates (invalid candidates erroneously predicted feasible).

    When `safety_z > 0` and ensemble standard deviations are provided, evaluates
    uncertainty-conservative screening:
      pred_sec - safety_z * pred_sec_std >= lambda_min
      pred_log2_dfp + safety_z * pred_dfp_std <= max_log2_dfp.
    """
    true_sec = np.asarray(true_sec, dtype=np.float64)
    true_log2_dfp = np.asarray(true_log2_dfp, dtype=np.float64)
    pred_sec = np.asarray(pred_sec, dtype=np.float64)
    pred_log2_dfp = np.asarray(pred_log2_dfp, dtype=np.float64)

    eff_pred_sec = pred_sec.copy()
    eff_pred_dfp = pred_log2_dfp.copy()
    if safety_z > 0.0 and pred_sec_std is not None and pred_dfp_std is not None:
        eff_pred_sec = pred_sec - safety_z * np.asarray(pred_sec_std, dtype=np.float64)
        eff_pred_dfp = pred_log2_dfp + safety_z * np.asarray(pred_dfp_std, dtype=np.float64)

    true_sec_ok = true_sec >= lambda_min
    true_dfp_ok = true_log2_dfp <= max_log2_dfp
    true_feasible = true_sec_ok & true_dfp_ok

    pred_sec_ok = eff_pred_sec >= lambda_min
    pred_dfp_ok = eff_pred_dfp <= max_log2_dfp
    pred_feasible = pred_sec_ok & pred_dfp_ok

    n_total = len(true_sec)
    n_infeasible = int(np.sum(~true_feasible))
    n_feasible = int(np.sum(true_feasible))
    n_false_safe = int(np.sum((~true_feasible) & pred_feasible))
    n_false_unsafe = int(np.sum(true_feasible & (~pred_feasible)))

    n_sec_infeasible = int(np.sum(~true_sec_ok))
    n_sec_false_safe = int(np.sum((~true_sec_ok) & pred_sec_ok))

    n_dfp_infeasible = int(np.sum(~true_dfp_ok))
    n_dfp_false_safe = int(np.sum((~true_dfp_ok) & pred_dfp_ok))

    return {
        "n_total": int(n_total),
        "n_true_feasible": n_feasible,
        "n_true_infeasible": n_infeasible,
        "n_false_safe": n_false_safe,
        "n_false_unsafe": n_false_unsafe,
        "false_safe_rate_conditional": (n_false_safe / n_infeasible) if n_infeasible > 0 else 0.0,
        "false_safe_rate_overall": (n_false_safe / n_total) if n_total > 0 else 0.0,
        "false_unsafe_rate_conditional": (n_false_unsafe / n_feasible) if n_feasible > 0 else 0.0,
        "security_false_safe_rate": (n_sec_false_safe / n_sec_infeasible) if n_sec_infeasible > 0 else 0.0,
        "dfp_false_safe_rate": (n_dfp_false_safe / n_dfp_infeasible) if n_dfp_infeasible > 0 else 0.0,
        "safety_z": float(safety_z),
    }


def evaluate_surrogate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: Optional[np.ndarray] = None,
    lambda_min: float = 128.0,
    max_log2_dfp: float = -128.0,
) -> Dict[str, object]:
    """Full surrogate evaluation report across security, log2-DFP, and false-safe risk."""
    sec_m = regression_metrics(y_true[:, 0], y_pred[:, 0])
    dfp_m = regression_metrics(y_true[:, 1], y_pred[:, 1])
    fs_raw = false_safe_metrics(
        y_true[:, 0], y_true[:, 1], y_pred[:, 0], y_pred[:, 1],
        lambda_min=lambda_min, max_log2_dfp=max_log2_dfp,
    )
    out: Dict[str, object] = {
        "security": sec_m,
        "log2_dfp": dfp_m,
        "false_safe_raw": fs_raw,
    }
    if y_std is not None:
        fs_cons = false_safe_metrics(
            y_true[:, 0], y_true[:, 1], y_pred[:, 0], y_pred[:, 1],
            lambda_min=lambda_min, max_log2_dfp=max_log2_dfp,
            pred_sec_std=y_std[:, 0], pred_dfp_std=y_std[:, 1],
            safety_z=2.0,
        )
        # 95% coverage (+/- 1.96 sigma)
        cov_sec = float(np.mean(np.abs(y_true[:, 0] - y_pred[:, 0]) <= 1.96 * y_std[:, 0]))
        cov_dfp = float(np.mean(np.abs(y_true[:, 1] - y_pred[:, 1]) <= 1.96 * y_std[:, 1]))
        out["false_safe_conservative_2sigma"] = fs_cons
        out["uncertainty_calibration"] = {
            "mean_std_security": float(np.mean(y_std[:, 0])),
            "mean_std_log2_dfp": float(np.mean(y_std[:, 1])),
            "coverage_95_security": cov_sec,
            "coverage_95_log2_dfp": cov_dfp,
        }
    return out
