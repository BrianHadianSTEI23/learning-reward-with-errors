"""Experiment B: Uncompressed PKE Correctness & DFP Convolution vs Monte Carlo Validation."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List

from research.src.correctness.dfp import (
    evaluate_dfp_exact_convolution,
    evaluate_dfp_monte_carlo,
)
from research.src.correctness.pke import ModuleLWEParams
from research.src.distributions.discrete import DistributionSpec


def main() -> None:
    t0 = time.perf_counter()
    results_dir = Path("research/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Small/moderate configurations where Monte Carlo can directly observe failures
    mc_configs = [
        ("Small-CBD2-q101", ModuleLWEParams(32, 2, 101, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2)), 6000),
        ("Small-CBD2-q113", ModuleLWEParams(32, 2, 113, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2)), 6000),
        ("Small-CBD3-q157", ModuleLWEParams(32, 2, 157, DistributionSpec("cbd", 3), DistributionSpec("cbd", 3)), 6000),
        ("Small-DG1.2-q131", ModuleLWEParams(32, 2, 131, DistributionSpec("discrete_gaussian", 1.2), DistributionSpec("discrete_gaussian", 1.2)), 6000),
        ("Small-Mix-CBD2-DG1.5-q137", ModuleLWEParams(32, 2, 137, DistributionSpec("cbd", 2), DistributionSpec("discrete_gaussian", 1.5)), 6000),
        ("Med-CBD2-q257", ModuleLWEParams(64, 3, 257, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2)), 4000),
    ]

    mc_rows: List[Dict[str, object]] = []
    for idx, (name, params, n_trials) in enumerate(mc_configs):
        conv = evaluate_dfp_exact_convolution(params)
        mc = evaluate_dfp_monte_carlo(params, n_trials=n_trials, seed=100 + idx, use_direct_residual=True)
        # Also verify full KeyGen-Enc-Dec algebraic pipeline on 100 trials for the first config
        full_pke_check = None
        if idx == 0:
            mc_full = evaluate_dfp_monte_carlo(params, n_trials=200, seed=999, use_direct_residual=False)
            full_pke_check = mc_full.to_dict()

        mc_rows.append(
            {
                "name": name,
                "params": params.to_dict(),
                "convolution": conv.to_dict(),
                "monte_carlo": mc.to_dict(),
                "exact_marginal_ber_avg_msg": 2.0 ** conv.marginal_log2_fail_prob_avg_msg,
                "exact_union_bound_dfp_avg_msg": 2.0 ** conv.union_bound_log2_dfp_avg_msg,
                "exact_union_bound_dfp_wc": 2.0 ** conv.union_bound_log2_dfp,
                "full_pke_pipeline_check": full_pke_check,
            }
        )

    # 2. Cryptographic-scale sweep: log2(DFP_UB) vs noise std across moduli for N=256, k=3
    sweep_moduli = [1229, 2053, 3329, 6143]
    sweep_cbd = [1, 2, 3, 4, 5, 6, 8]
    sweep_dg = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
    sweep_rows: List[Dict[str, object]] = []
    for q in sweep_moduli:
        for eta in sweep_cbd:
            p = ModuleLWEParams(256, 3, q, DistributionSpec("cbd", float(eta)), DistributionSpec("cbd", float(eta)))
            r = evaluate_dfp_exact_convolution(p)
            sweep_rows.append(
                {
                    "q": q,
                    "family": "cbd",
                    "param": eta,
                    "dist_std": p.dist_s().std(),
                    "noise_std": r.noise_std_exact,
                    "union_bound_log2_dfp": r.union_bound_log2_dfp,
                    "method": r.method,
                }
            )
        for sigma in sweep_dg:
            p = ModuleLWEParams(
                256, 3, q,
                DistributionSpec("discrete_gaussian", sigma),
                DistributionSpec("discrete_gaussian", sigma),
            )
            r = evaluate_dfp_exact_convolution(p)
            sweep_rows.append(
                {
                    "q": q,
                    "family": "discrete_gaussian",
                    "param": sigma,
                    "dist_std": p.dist_s().std(),
                    "noise_std": r.noise_std_exact,
                    "union_bound_log2_dfp": r.union_bound_log2_dfp,
                    "method": r.method,
                }
            )

    payload = {
        "experiment": "Experiment B — Correctness & DFP Validation",
        "runtime_seconds": time.perf_counter() - t0,
        "mc_validation": mc_rows,
        "crypto_scale_sweep_N256_k3": sweep_rows,
    }
    (results_dir / "exp_b_correctness.json").write_text(json.dumps(payload, indent=2))
    print(f"Experiment B complete in {payload['runtime_seconds']:.2f}s.")


if __name__ == "__main__":
    main()
