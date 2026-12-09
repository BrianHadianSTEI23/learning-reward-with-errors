"""Baseline multi-objective optimizers under fixed exact-evaluation budgets.

Implements:
  1. Random Search (exact evaluation of uniformly sampled unique configurations).
  2. Constrained NSGA-II (Deb et al. 2002) with constrained Pareto dominance,
     crowding distance, binary tournament selection, uniform crossover, and
     discrete coordinate mutation.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from research.src.optimization.pareto import (
    compute_hypervolume_3d,
    constraint_violation,
    dominates,
    extract_pareto_front,
    objective_vector_min,
)
from research.src.surrogate.dataset import DesignSpace, EvaluatedConfig, ExactEvaluator


@dataclass
class OptimizationRunResult:
    """Standardized output for fair algorithm comparison under identical exact budgets."""

    algorithm: str
    seed: int
    exact_eval_budget: int
    exact_evals_used: int
    runtime_seconds: float
    all_evaluated: List[EvaluatedConfig]
    pareto_front: List[EvaluatedConfig]
    hypervolume_history: List[Tuple[int, float]]
    final_hypervolume: float
    n_feasible_found: int
    extra: Dict[str, object]

    def summary_dict(self) -> Dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "seed": self.seed,
            "exact_eval_budget": self.exact_eval_budget,
            "exact_evals_used": self.exact_evals_used,
            "runtime_seconds": self.runtime_seconds,
            "n_feasible_found": self.n_feasible_found,
            "pareto_front_size": len(self.pareto_front),
            "final_hypervolume": self.final_hypervolume,
            "hypervolume_history": [[int(e), float(h)] for e, h in self.hypervolume_history],
            "extra": self.extra,
        }


def run_random_search(
    space: DesignSpace,
    budget: int,
    seed: int,
    lambda_min: float = 128.0,
    max_log2_dfp: float = -128.0,
    sample_mode: str = "conservative_ct",
    prefer_official_estimator: bool = False,
) -> OptimizationRunResult:
    """Uniform random search over unique configurations up to `budget` exact evaluations."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    evaluator = ExactEvaluator(
        lambda_min=lambda_min,
        max_log2_dfp=max_log2_dfp,
        sample_mode=sample_mode,
        prefer_official_estimator=prefer_official_estimator,
    )

    seen: set[Tuple[int, int, int, int, int]] = set()
    evaluated: List[EvaluatedConfig] = []
    hv_history: List[Tuple[int, float]] = []

    while evaluator.unique_eval_count < budget and len(seen) < space.total_cardinality:
        tup = (
            int(rng.integers(0, len(space.N_values))),
            int(rng.integers(0, len(space.k_values))),
            int(rng.integers(0, len(space.q_values))),
            int(rng.integers(0, len(space.dist_specs))),
            int(rng.integers(0, len(space.dist_specs))),
        )
        if tup in seen:
            continue
        seen.add(tup)
        rec = evaluator.evaluate(space.from_indices(tup))
        evaluated.append(rec)
        if evaluator.unique_eval_count % 10 == 0 or evaluator.unique_eval_count == budget:
            hv = compute_hypervolume_3d(evaluated, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
            hv_history.append((evaluator.unique_eval_count, hv))

    front = extract_pareto_front(evaluated)
    final_hv = compute_hypervolume_3d(evaluated, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
    elapsed = time.perf_counter() - t0
    return OptimizationRunResult(
        algorithm="random_search",
        seed=seed,
        exact_eval_budget=budget,
        exact_evals_used=evaluator.unique_eval_count,
        runtime_seconds=elapsed,
        all_evaluated=evaluated,
        pareto_front=front,
        hypervolume_history=hv_history,
        final_hypervolume=final_hv,
        n_feasible_found=sum(1 for r in evaluated if r.feasible),
        extra={},
    )


def _constrained_dominates(
    a: EvaluatedConfig,
    b: EvaluatedConfig,
    lambda_min: float,
    max_log2_dfp: float,
) -> bool:
    """Deb et al. (2002) constrained-domination principle."""
    if a.feasible and not b.feasible:
        return True
    if not a.feasible and b.feasible:
        return False
    if not a.feasible and not b.feasible:
        return constraint_violation(a, lambda_min, max_log2_dfp) < constraint_violation(
            b, lambda_min, max_log2_dfp
        )
    return dominates(objective_vector_min(a), objective_vector_min(b))


def _fast_nondominated_sort(
    pop: Sequence[EvaluatedConfig],
    lambda_min: float,
    max_log2_dfp: float,
) -> List[List[int]]:
    n = len(pop)
    dom_set: List[List[int]] = [[] for _ in range(n)]
    dom_count = [0] * n
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _constrained_dominates(pop[p], pop[q], lambda_min, max_log2_dfp):
                dom_set[p].append(q)
            elif _constrained_dominates(pop[q], pop[p], lambda_min, max_log2_dfp):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dom_set[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    fronts.pop()
    return fronts


def _crowding_distance(pop: Sequence[EvaluatedConfig], front_indices: Sequence[int]) -> Dict[int, float]:
    m = len(front_indices)
    dist = {idx: 0.0 for idx in front_indices}
    if m <= 2:
        for idx in front_indices:
            dist[idx] = float("inf")
        return dist

    objs = {idx: objective_vector_min(pop[idx]) for idx in front_indices}
    for dim in range(3):
        ordered = sorted(front_indices, key=lambda idx: objs[idx][dim])
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        lo = objs[ordered[0]][dim]
        hi = objs[ordered[-1]][dim]
        span = hi - lo
        if span <= 1e-12:
            continue
        for k in range(1, m - 1):
            dist[ordered[k]] += (objs[ordered[k + 1]][dim] - objs[ordered[k - 1]][dim]) / span
    return dist


def run_nsga2(
    space: DesignSpace,
    budget: int,
    seed: int,
    population_size: int = 30,
    crossover_prob: float = 0.9,
    mutation_prob: float = 0.25,
    lambda_min: float = 128.0,
    max_log2_dfp: float = -128.0,
    sample_mode: str = "conservative_ct",
    prefer_official_estimator: bool = False,
) -> OptimizationRunResult:
    """Constrained NSGA-II on the discrete Module-LWE design space."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    evaluator = ExactEvaluator(
        lambda_min=lambda_min,
        max_log2_dfp=max_log2_dfp,
        sample_mode=sample_mode,
        prefer_official_estimator=prefer_official_estimator,
    )

    bounds = [
        len(space.N_values),
        len(space.k_values),
        len(space.q_values),
        len(space.dist_specs),
        len(space.dist_specs),
    ]

    def random_genome() -> Tuple[int, int, int, int, int]:
        return tuple(int(rng.integers(0, b)) for b in bounds)  # type: ignore[return-value]

    def mutate(g: Tuple[int, int, int, int, int]) -> Tuple[int, int, int, int, int]:
        arr = list(g)
        for j, b in enumerate(bounds):
            if rng.random() < mutation_prob:
                # Local step (+/- 1 or +/- 2) 70% of time, random jump 30%
                if rng.random() < 0.70:
                    step = int(rng.choice([-2, -1, 1, 2]))
                    arr[j] = int(np.clip(arr[j] + step, 0, b - 1))
                else:
                    arr[j] = int(rng.integers(0, b))
        return tuple(arr)  # type: ignore[return-value]

    def crossover(
        g1: Tuple[int, int, int, int, int], g2: Tuple[int, int, int, int, int]
    ) -> Tuple[int, int, int, int, int]:
        if rng.random() > crossover_prob:
            return g1
        return tuple(g1[j] if rng.random() < 0.5 else g2[j] for j in range(5))  # type: ignore[return-value]

    # Initial population
    pop_genomes: List[Tuple[int, int, int, int, int]] = []
    seen_init: set[Tuple[int, int, int, int, int]] = set()
    while len(pop_genomes) < min(population_size, budget):
        g = random_genome()
        if g not in seen_init:
            seen_init.add(g)
            pop_genomes.append(g)

    all_evaluated: List[EvaluatedConfig] = []
    eval_keys: set[Tuple[object, ...]] = set()
    hv_history: List[Tuple[int, float]] = []

    def eval_genome(g: Tuple[int, int, int, int, int]) -> EvaluatedConfig:
        p = space.from_indices(g)
        rec = evaluator.evaluate(p)
        if p.key() not in eval_keys:
            eval_keys.add(p.key())
            all_evaluated.append(rec)
            if evaluator.unique_eval_count % 10 == 0 or evaluator.unique_eval_count == budget:
                hv = compute_hypervolume_3d(all_evaluated, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
                hv_history.append((evaluator.unique_eval_count, hv))
        return rec

    pop_records = [eval_genome(g) for g in pop_genomes]
    generations = 1

    while evaluator.unique_eval_count < budget:
        generations += 1
        fronts = _fast_nondominated_sort(pop_records, lambda_min, max_log2_dfp)
        rank_of: Dict[int, int] = {}
        crowd_of: Dict[int, float] = {}
        for r_idx, f in enumerate(fronts):
            cd = _crowding_distance(pop_records, f)
            for idx in f:
                rank_of[idx] = r_idx
                crowd_of[idx] = cd[idx]

        def tournament() -> Tuple[int, int, int, int, int]:
            i1 = int(rng.integers(0, len(pop_records)))
            i2 = int(rng.integers(0, len(pop_records)))
            if rank_of[i1] < rank_of[i2]:
                return pop_genomes[i1]
            if rank_of[i2] < rank_of[i1]:
                return pop_genomes[i2]
            return pop_genomes[i1] if crowd_of[i1] >= crowd_of[i2] else pop_genomes[i2]

        offspring_genomes: List[Tuple[int, int, int, int, int]] = []
        offspring_records: List[EvaluatedConfig] = []
        attempts = 0
        target_offspring = min(population_size, budget - evaluator.unique_eval_count)
        while len(offspring_genomes) < target_offspring and attempts < target_offspring * 12:
            attempts += 1
            p1, p2 = tournament(), tournament()
            child = mutate(crossover(p1, p2))
            if space.from_indices(child).key() in eval_keys:
                continue
            offspring_genomes.append(child)
            offspring_records.append(eval_genome(child))
            if evaluator.unique_eval_count >= budget:
                break

        # If mutation couldn't find enough novel offspring, inject random novel candidates
        while len(offspring_genomes) < target_offspring and evaluator.unique_eval_count < budget:
            cand = random_genome()
            if space.from_indices(cand).key() in eval_keys:
                continue
            offspring_genomes.append(cand)
            offspring_records.append(eval_genome(cand))

        # Elitist survival selection (pop + offspring -> next pop of size population_size)
        combined_genomes = pop_genomes + offspring_genomes
        combined_records = pop_records + offspring_records
        c_fronts = _fast_nondominated_sort(combined_records, lambda_min, max_log2_dfp)
        next_genomes: List[Tuple[int, int, int, int, int]] = []
        next_records: List[EvaluatedConfig] = []
        for f in c_fronts:
            if len(next_records) + len(f) <= population_size:
                for idx in f:
                    next_genomes.append(combined_genomes[idx])
                    next_records.append(combined_records[idx])
            else:
                cd = _crowding_distance(combined_records, f)
                rem = population_size - len(next_records)
                ordered = sorted(f, key=lambda idx: cd[idx], reverse=True)[:rem]
                for idx in ordered:
                    next_genomes.append(combined_genomes[idx])
                    next_records.append(combined_records[idx])
                break
        pop_genomes = next_genomes
        pop_records = next_records

    front = extract_pareto_front(all_evaluated)
    final_hv = compute_hypervolume_3d(all_evaluated, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
    elapsed = time.perf_counter() - t0
    return OptimizationRunResult(
        algorithm="nsga2",
        seed=seed,
        exact_eval_budget=budget,
        exact_evals_used=evaluator.unique_eval_count,
        runtime_seconds=elapsed,
        all_evaluated=all_evaluated,
        pareto_front=front,
        hypervolume_history=hv_history,
        final_hypervolume=final_hv,
        n_feasible_found=sum(1 for r in all_evaluated if r.feasible),
        extra={"generations": generations, "population_size": population_size},
    )
