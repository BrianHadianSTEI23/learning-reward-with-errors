"""Master script to execute all experiments (A through E) and generate figures."""

from __future__ import annotations

import time

from research.experiments import (
    generate_figures,
    run_exp_a_distributions,
    run_exp_b_correctness,
    run_exp_c_security,
    run_exp_d_surrogate,
    run_exp_e_optimization,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Running Experiment A: Distribution Validation ===")
    run_exp_a_distributions.main()
    print("=== Running Experiment B: Correctness & DFP Validation ===")
    run_exp_b_correctness.main()
    print("=== Running Experiment C: Security Estimation & ML-KEM Reference ===")
    run_exp_c_security.main()
    print("=== Running Experiment D: Neural Surrogate & GBT Baseline ===")
    run_exp_d_surrogate.main()
    print("=== Running Experiment E: Multi-Objective Optimization ===")
    run_exp_e_optimization.main()
    print("=== Generating Publication Figures ===")
    generate_figures.main()
    print(f"=== All experiments and figures completed in {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
