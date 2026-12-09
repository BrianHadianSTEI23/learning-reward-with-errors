"""Experiment E: Multi-Objective Optimization Comparison (Random Search vs NSGA-II vs Surrogate-PPO)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from research.src.optimization.baselines import (
    OptimizationRunResult,
    run_nsga2,
    run_random_search,
)
from research.src.optimization.pareto import (
    best_balanced_candidate,
    compute_hypervolume_3d,
    extract_pareto_front,
)
from research.src.optimization.ppo import run_surrogate_assisted_ppo
from research.src.surrogate.dataset import EvaluatedConfig, build_design_space_from_config


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path("research/config/experiment_config.yaml").read_text())
    results_dir = Path("research/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    space = build_design_space_from_config(cfg)
    lambda_min = float(cfg["constraints"]["lambda_min_bits"])
    max_log2_dfp = float(cfg["constraints"]["max_log2_dfp"])
    opt_cfg = cfg["optimization"]
    budget = int(opt_cfg["exact_eval_budget"])
    seeds = [int(s) for s in opt_cfg["seeds"]]
    sample_mode = str(cfg["security"]["sample_mode"])
    device = str(cfg["project"]["device"])

    all_runs: List[OptimizationRunResult] = []
    by_algo: Dict[str, List[OptimizationRunResult]] = {
        "random_search": [],
        "nsga2": [],
        "surrogate_ppo": [],
    }

    for seed in seeds:
        print(f"--- Running seed {seed} (exact budget={budget}) ---")
        r_rand = run_random_search(
            space=space,
            budget=budget,
            seed=seed,
            lambda_min=lambda_min,
            max_log2_dfp=max_log2_dfp,
            sample_mode=sample_mode,
        )
        print(f"  Random Search: HV={r_rand.final_hypervolume:.4f}, feas={r_rand.n_feasible_found}, front={len(r_rand.pareto_front)}, time={r_rand.runtime_seconds:.2f}s")

        nsga_cfg = opt_cfg["nsga2"]
        r_nsga = run_nsga2(
            space=space,
            budget=budget,
            seed=seed,
            population_size=int(nsga_cfg["population_size"]),
            crossover_prob=float(nsga_cfg["crossover_prob"]),
            mutation_prob=float(nsga_cfg["mutation_prob"]),
            lambda_min=lambda_min,
            max_log2_dfp=max_log2_dfp,
            sample_mode=sample_mode,
        )
        print(f"  NSGA-II:       HV={r_nsga.final_hypervolume:.4f}, feas={r_nsga.n_feasible_found}, front={len(r_nsga.pareto_front)}, time={r_nsga.runtime_seconds:.2f}s")

        ppo_cfg = opt_cfg["ppo"]
        r_ppo = run_surrogate_assisted_ppo(
            space=space,
            budget=budget,
            seed=seed,
            initial_exact_warmstart=int(ppo_cfg["initial_exact_warmstart"]),
            rounds=int(ppo_cfg["rounds"]),
            exact_verify_per_round=int(ppo_cfg["exact_verify_per_round"]),
            rl_steps_per_round=int(ppo_cfg["rl_steps_per_round"]),
            episode_length=int(ppo_cfg["episode_length"]),
            lr=float(ppo_cfg["lr"]),
            gamma=float(ppo_cfg["gamma"]),
            gae_lambda=float(ppo_cfg["gae_lambda"]),
            clip_eps=float(ppo_cfg["clip_eps"]),
            entropy_coef=float(ppo_cfg["entropy_coef"]),
            value_coef=float(ppo_cfg["value_coef"]),
            ppo_epochs=int(ppo_cfg["ppo_epochs"]),
            uncertainty_bonus=float(ppo_cfg["uncertainty_bonus"]),
            lambda_min=lambda_min,
            max_log2_dfp=max_log2_dfp,
            device=device,
            sample_mode=sample_mode,
        )
        print(f"  Surrogate-PPO: HV={r_ppo.final_hypervolume:.4f}, feas={r_ppo.n_feasible_found}, front={len(r_ppo.pareto_front)}, time={r_ppo.runtime_seconds:.2f}s")

        for r in (r_rand, r_nsga, r_ppo):
            all_runs.append(r)
            by_algo[r.algorithm].append(r)

    # Aggregate statistics per algorithm
    algo_summary: Dict[str, Dict[str, object]] = {}
    pareto_rows: List[Dict[str, object]] = []
    combined_records: List[EvaluatedConfig] = []

    for algo, runs in by_algo.items():
        hvs = [r.final_hypervolume for r in runs]
        feas = [r.n_feasible_found for r in runs]
        fronts = [len(r.pareto_front) for r in runs]
        times = [r.runtime_seconds for r in runs]

        algo_all = [rec for r in runs for rec in r.all_evaluated]
        combined_records.extend(algo_all)
        union_front = extract_pareto_front(algo_all)
        union_hv = compute_hypervolume_3d(algo_all, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
        knee = best_balanced_candidate(union_front, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)

        for rec in union_front:
            row = rec.to_flat_dict()
            row["algorithm"] = algo
            pareto_rows.append(row)

        algo_summary[algo] = {
            "exact_eval_budget_per_run": budget,
            "n_seeds": len(runs),
            "hv_mean": float(np.mean(hvs)),
            "hv_std": float(np.std(hvs, ddof=1)) if len(hvs) > 1 else 0.0,
            "hv_min": float(np.min(hvs)),
            "hv_max": float(np.max(hvs)),
            "feasible_mean": float(np.mean(feas)),
            "feasible_std": float(np.std(feas, ddof=1)) if len(feas) > 1 else 0.0,
            "pareto_size_mean": float(np.mean(fronts)),
            "runtime_mean_seconds": float(np.mean(times)),
            "union_pareto_size": len(union_front),
            "union_hypervolume": union_hv,
            "best_balanced_candidate": knee.to_flat_dict() if knee is not None else None,
        }

    # Global combined Pareto frontier across all algorithms
    global_front = extract_pareto_front(combined_records)
    global_hv = compute_hypervolume_3d(combined_records, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
    for rec in global_front:
        row = rec.to_flat_dict()
        row["algorithm"] = "global_combined"
        pareto_rows.append(row)

    pd.DataFrame(pareto_rows).to_csv(results_dir / "exp_e_pareto_fronts.csv", index=False)

    payload = {
        "experiment": "Experiment E — Multi-Objective Optimization Comparison",
        "design_space_cardinality": space.total_cardinality,
        "exact_eval_budget_per_run": budget,
        "seeds": seeds,
        "constraints": {"lambda_min_bits": lambda_min, "max_log2_dfp": max_log2_dfp},
        "algorithm_summary": algo_summary,
        "global_combined_pareto_size": len(global_front),
        "global_combined_hypervolume": global_hv,
        "global_pareto_candidates": [r.to_flat_dict() for r in global_front],
        "per_run_details": [r.summary_dict() for r in all_runs],
        "runtime_seconds": time.perf_counter() - t0,
    }
    (results_dir / "exp_e_optimization.json").write_text(json.dumps(payload, indent=2))
    print(f"Experiment E complete in {payload['runtime_seconds']:.2f}s | Global Pareto size={len(global_front)}, Global HV={global_hv:.4f}")


if __name__ == "__main__":
    main()
