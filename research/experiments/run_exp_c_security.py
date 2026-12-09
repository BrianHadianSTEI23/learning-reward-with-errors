"""Experiment C: Flattened-LWE Security Estimation and ML-KEM Reference Benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List

import pandas as pd

from research.src.correctness.dfp import evaluate_dfp_exact_convolution
from research.src.correctness.pke import ModuleLWEParams, compute_communication_sizes
from research.src.distributions.discrete import DistributionSpec
from research.src.security.estimator import (
    estimate_security,
    official_lattice_estimator_available,
)
from research.src.security.reference import validate_ml_kem_references


def main() -> None:
    t0 = time.perf_counter()
    results_dir = Path("research/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    ml_kem_report = validate_ml_kem_references()

    configs = [
        ("Ref-ML-KEM-512-Uncomp", ModuleLWEParams(256, 2, 3329, DistributionSpec("cbd", 3), DistributionSpec("cbd", 3))),
        ("Ref-ML-KEM-768-Uncomp", ModuleLWEParams(256, 3, 3329, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))),
        ("Ref-ML-KEM-1024-Uncomp", ModuleLWEParams(256, 4, 3329, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))),
        ("Exp-Compact-N128-k4-q1229-CBD2", ModuleLWEParams(128, 4, 1229, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))),
        ("Exp-Compact-N128-k5-q2053-DG1.5", ModuleLWEParams(128, 5, 2053, DistributionSpec("discrete_gaussian", 1.5), DistributionSpec("discrete_gaussian", 1.5))),
        ("Exp-Asym-N256-k2-q2053-CBD1-DG2.5", ModuleLWEParams(256, 2, 2053, DistributionSpec("cbd", 1), DistributionSpec("discrete_gaussian", 2.5))),
        ("Exp-NarrowS-N256-k3-q3329-DG0.6-DG2.0", ModuleLWEParams(256, 3, 3329, DistributionSpec("discrete_gaussian", 0.6), DistributionSpec("discrete_gaussian", 2.0))),
        ("Exp-HighNoise-N256-k3-q6143-DG3.0", ModuleLWEParams(256, 3, 6143, DistributionSpec("discrete_gaussian", 3.0), DistributionSpec("discrete_gaussian", 3.0))),
        ("Exp-LargeQ-N256-k3-q12289-CBD6", ModuleLWEParams(256, 3, 12289, DistributionSpec("cbd", 6), DistributionSpec("cbd", 6))),
        ("Exp-HighRank-N256-k5-q3329-CBD2", ModuleLWEParams(256, 5, 3329, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))),
    ]

    rows: List[Dict[str, object]] = []
    full_records: List[Dict[str, object]] = []
    for name, params in configs:
        sec = estimate_security(params, sample_mode="conservative_ct", prefer_official_estimator=True)
        dfp = evaluate_dfp_exact_convolution(params)
        sz = compute_communication_sizes(params)
        rows.append(
            {
                "config_name": name,
                "N": params.N,
                "k": params.k,
                "n_eff": params.n_eff,
                "q": params.q,
                "chi_s": params.chi_s.label(),
                "chi_e": params.chi_e.label(),
                "lambda_rop_log2": round(sec.lambda_proxy_rop_log2, 2),
                "core_svp_c": round(sec.lambda_proxy_core_svp_c, 2),
                "core_svp_q": round(sec.lambda_proxy_core_svp_q, 2),
                "best_attack": sec.best_attack,
                "bkz_beta": sec.best_bkz_beta,
                "memory_log2": round(sec.best_memory_log2, 2),
                "union_bound_log2_dfp": round(dfp.union_bound_log2_dfp, 2),
                "total_comm_bytes": sz["total_comm_bytes"],
                "backend": sec.backend,
            }
        )
        full_records.append(
            {
                "config_name": name,
                "params": params.to_dict(),
                "security": sec.to_dict(),
                "dfp": dfp.to_dict(),
                "sizes": sz,
            }
        )

    pd.DataFrame(rows).to_csv(results_dir / "exp_c_security_table.csv", index=False)
    payload = {
        "experiment": "Experiment C — Security Estimation & Reference Validation",
        "official_lattice_estimator_available": official_lattice_estimator_available(),
        "runtime_seconds": time.perf_counter() - t0,
        "ml_kem_reference_validation": ml_kem_report,
        "summary_table": rows,
        "detailed_records": full_records,
    }
    (results_dir / "exp_c_security.json").write_text(json.dumps(payload, indent=2))
    print(f"Experiment C complete in {payload['runtime_seconds']:.2f}s ({len(rows)} configs).")


if __name__ == "__main__":
    main()
