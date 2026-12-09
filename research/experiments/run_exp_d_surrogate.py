"""Experiment D: Neural Surrogate Ensemble Training, Held-Out OOD Evaluation, Pruning, and GBT Baseline."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict

import numpy as np
import pandas as pd
import torch
import yaml

from research.src.evaluation.metrics import evaluate_surrogate_predictions
from research.src.surrogate.dataset import (
    ExactEvaluator,
    build_design_space_from_config,
    records_to_dataframe,
)
from research.src.surrogate.models import GBTSurrogateBaseline, SurrogateMLPEnsemble


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path("research/config/experiment_config.yaml").read_text())
    results_dir = Path("research/results")
    models_dir = Path("research/models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    space = build_design_space_from_config(cfg)
    lambda_min = float(cfg["constraints"]["lambda_min_bits"])
    max_log2_dfp = float(cfg["constraints"]["max_log2_dfp"])
    surr_cfg = cfg["surrogate"]
    seed = int(cfg["project"]["seed"])

    evaluator = ExactEvaluator(
        lambda_min=lambda_min,
        max_log2_dfp=max_log2_dfp,
        sample_mode=str(cfg["security"]["sample_mode"]),
        prefer_official_estimator=False,
    )

    # Generate stratified exact dataset
    t_eval0 = time.perf_counter()
    n_dataset = int(surr_cfg["dataset_size"])
    params_list = space.sample_unique_params(n_dataset, seed=seed)
    records = [evaluator.evaluate(p) for p in params_list]
    exact_eval_time = time.perf_counter() - t_eval0

    df = records_to_dataframe(records)
    df.to_csv(results_dir / "exact_dataset_800.csv", index=False)

    X = space.encode_batch(params_list)
    Y = np.array(
        [[r.lambda_proxy_rop_log2, r.union_bound_log2_dfp_clamped] for r in records],
        dtype=np.float64,
    )

    # 1. Held-out Out-of-Distribution (OOD) Split:
    # Hold out unseen modulus q = 5119 AND unseen discrete Gaussian sigma = 1.25
    is_ood = np.array(
        [
            (p.q == 5119)
            or (p.chi_s.family == "discrete_gaussian" and abs(p.chi_s.param - 1.25) < 1e-9)
            or (p.chi_e.family == "discrete_gaussian" and abs(p.chi_e.param - 1.25) < 1e-9)
            for p in params_list
        ],
        dtype=bool,
    )
    in_dist_idx = np.flatnonzero(~is_ood)
    ood_idx = np.flatnonzero(is_ood)

    # Split in-distribution samples into train (70%), val (15%), test (15%)
    rng = np.random.default_rng(seed)
    rng.shuffle(in_dist_idx)
    n_id = len(in_dist_idx)
    n_tr = int(round(float(surr_cfg["train_ratio"]) * n_id))
    n_va = int(round(float(surr_cfg["val_ratio"]) * n_id))
    tr_idx = in_dist_idx[:n_tr]
    va_idx = in_dist_idx[n_tr : n_tr + n_va]
    te_idx = in_dist_idx[n_tr + n_va :]

    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_va, Y_va = X[va_idx], Y[va_idx]
    X_te, Y_te = X[te_idx], Y[te_idx]
    X_ood, Y_ood = X[ood_idx], Y[ood_idx]

    # 2. Train Neural Surrogate MLP Ensemble (CUDA RTX 3050)
    t_mlp0 = time.perf_counter()
    ens = SurrogateMLPEnsemble(
        input_dim=X.shape[1],
        ensemble_size=int(surr_cfg["ensemble_size"]),
        hidden_dims=surr_cfg["hidden_dims"],
        dropout=float(surr_cfg["dropout"]),
        lr=float(surr_cfg["lr"]),
        weight_decay=float(surr_cfg["weight_decay"]),
        batch_size=int(surr_cfg["batch_size"]),
        max_epochs=int(surr_cfg["max_epochs"]),
        patience=int(surr_cfg["patience"]),
        device=str(cfg["project"]["device"]),
        seeds=surr_cfg["seeds"],
    )
    train_info = ens.fit(X_tr, Y_tr, X_va, Y_va)
    mlp_train_time = time.perf_counter() - t_mlp0
    ens.save(models_dir / "surrogate_mlp_ensemble.pt")

    # Evaluate inference latency vs exact evaluator
    t_inf0 = time.perf_counter()
    pred_te, std_te = ens.predict(X_te)
    mlp_inf_ms_per_sample = 1000.0 * (time.perf_counter() - t_inf0) / max(1, len(X_te))
    exact_ms_per_sample = 1000.0 * exact_eval_time / max(1, len(records))

    pred_ood, std_ood = ens.predict(X_ood)
    metrics_mlp_test = evaluate_surrogate_predictions(Y_te, pred_te, std_te, lambda_min, max_log2_dfp)
    metrics_mlp_ood = evaluate_surrogate_predictions(Y_ood, pred_ood, std_ood, lambda_min, max_log2_dfp)

    # 3. Evaluate 30% Unstructured Magnitude Pruning Comparison (honest empirical comparison)
    pruned_ens = ens.prune_copy(sparsity=0.30)
    pred_te_pruned, std_te_pruned = pruned_ens.predict(X_te)
    pred_ood_pruned, std_ood_pruned = pruned_ens.predict(X_ood)
    metrics_pruned_test = evaluate_surrogate_predictions(
        Y_te, pred_te_pruned, std_te_pruned, lambda_min, max_log2_dfp
    )
    metrics_pruned_ood = evaluate_surrogate_predictions(
        Y_ood, pred_ood_pruned, std_ood_pruned, lambda_min, max_log2_dfp
    )

    # 4. Gradient-Boosted Tree Baseline (LightGBM)
    t_gbt0 = time.perf_counter()
    gbt = GBTSurrogateBaseline(seed=seed)
    gbt.fit(np.vstack([X_tr, X_va]), np.vstack([Y_tr, Y_va]))
    gbt_train_time = time.perf_counter() - t_gbt0
    pred_te_gbt = gbt.predict(X_te)
    pred_ood_gbt = gbt.predict(X_ood)
    metrics_gbt_test = evaluate_surrogate_predictions(Y_te, pred_te_gbt, None, lambda_min, max_log2_dfp)
    metrics_gbt_ood = evaluate_surrogate_predictions(Y_ood, pred_ood_gbt, None, lambda_min, max_log2_dfp)

    # Save per-sample predictions for plotting
    pred_rows = []
    for split_name, idxs, yp, ys, yg in [
        ("in_dist_test", te_idx, pred_te, std_te, pred_te_gbt),
        ("held_out_ood", ood_idx, pred_ood, std_ood, pred_ood_gbt),
    ]:
        for local_i, global_i in enumerate(idxs):
            r = records[int(global_i)]
            pred_rows.append(
                {
                    "split": split_name,
                    "N": r.params.N,
                    "k": r.params.k,
                    "q": r.params.q,
                    "chi_s": r.params.chi_s.label(),
                    "chi_e": r.params.chi_e.label(),
                    "true_sec": r.lambda_proxy_rop_log2,
                    "true_log2_dfp": r.union_bound_log2_dfp_clamped,
                    "mlp_pred_sec": float(yp[local_i, 0]),
                    "mlp_std_sec": float(ys[local_i, 0]),
                    "mlp_pred_dfp": float(yp[local_i, 1]),
                    "mlp_std_dfp": float(ys[local_i, 1]),
                    "gbt_pred_sec": float(yg[local_i, 0]),
                    "gbt_pred_dfp": float(yg[local_i, 1]),
                    "true_feasible": r.feasible,
                }
            )
    pd.DataFrame(pred_rows).to_csv(results_dir / "exp_d_predictions.csv", index=False)

    payload: Dict[str, object] = {
        "experiment": "Experiment D — Neural Surrogate Ensemble & GBT Baseline",
        "device": str(ens.device),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "dataset_summary": {
            "total_exact_samples": len(records),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "n_in_dist_test": int(len(te_idx)),
            "n_held_out_ood": int(len(ood_idx)),
            "ood_definition": "q == 5119 or chi_s == DG(1.25) or chi_e == DG(1.25)",
            "overall_feasible_fraction": float(np.mean([r.feasible for r in records])),
            "exact_eval_total_seconds": exact_eval_time,
            "exact_ms_per_sample": exact_ms_per_sample,
        },
        "mlp_ensemble": {
            "train_seconds": mlp_train_time,
            "inference_ms_per_sample": mlp_inf_ms_per_sample,
            "speedup_vs_exact_per_sample": exact_ms_per_sample / max(mlp_inf_ms_per_sample, 1e-9),
            "train_info": train_info,
            "in_dist_test": metrics_mlp_test,
            "held_out_ood": metrics_mlp_ood,
        },
        "mlp_ensemble_pruned_30pct": {
            "sparsity": 0.30,
            "in_dist_test": metrics_pruned_test,
            "held_out_ood": metrics_pruned_ood,
        },
        "gbt_lightgbm_baseline": {
            "train_seconds": gbt_train_time,
            "in_dist_test": metrics_gbt_test,
            "held_out_ood": metrics_gbt_ood,
        },
        "runtime_seconds": time.perf_counter() - t0,
    }
    (results_dir / "exp_d_surrogate_metrics.json").write_text(json.dumps(payload, indent=2))
    print(
        f"Experiment D complete in {payload['runtime_seconds']:.2f}s | "
        f"MLP Test Sec RMSE={metrics_mlp_test['security']['rmse']:.2f}, "
        f"DFP RMSE={metrics_mlp_test['log2_dfp']['rmse']:.2f}, "
        f"FSR(raw)={metrics_mlp_test['false_safe_raw']['false_safe_rate_conditional']:.3f}, "
        f"FSR(2sig)={metrics_mlp_test['false_safe_conservative_2sigma']['false_safe_rate_conditional']:.3f}"
    )


if __name__ == "__main__":
    main()
