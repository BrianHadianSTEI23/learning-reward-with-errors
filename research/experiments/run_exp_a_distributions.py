"""Experiment A: Validation of Centered Binomial and Discrete Gaussian distributions."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np

from research.src.distributions.discrete import (
    CenteredBinomialDistribution,
    DiscreteGaussianDistribution,
)


def main() -> None:
    t0 = time.perf_counter()
    results_dir = Path("research/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    n_samples = 200_000
    seed = 42
    rng = np.random.default_rng(seed)

    distributions = [
        CenteredBinomialDistribution(1),
        CenteredBinomialDistribution(2),
        CenteredBinomialDistribution(3),
        CenteredBinomialDistribution(4),
        CenteredBinomialDistribution(6),
        CenteredBinomialDistribution(8),
        DiscreteGaussianDistribution(0.6, tail_sigma_mult=12.0),
        DiscreteGaussianDistribution(1.0, tail_sigma_mult=12.0),
        DiscreteGaussianDistribution(1.5, tail_sigma_mult=12.0),
        DiscreteGaussianDistribution(2.0, tail_sigma_mult=12.0),
        DiscreteGaussianDistribution(3.0, tail_sigma_mult=12.0),
    ]

    summary_rows: List[Dict[str, object]] = []
    pmf_curves: Dict[str, Dict[str, List[float]]] = {}

    for dist in distributions:
        samples = dist.sample(n_samples, rng)
        emp_mean = float(np.mean(samples))
        emp_var = float(np.var(samples, ddof=1))
        emp_min = int(np.min(samples))
        emp_max = int(np.max(samples))

        # Empirical PMF aligned to theoretical support
        sup = dist.support
        lo = int(sup[0])
        counts = np.zeros(len(sup), dtype=np.int64)
        idx = samples - lo
        valid = (idx >= 0) & (idx < len(sup))
        np.add.at(counts, idx[valid], 1)
        emp_pmf = counts / float(n_samples)

        max_pmf_err = float(np.max(np.abs(emp_pmf - dist.pmf)))
        tv_distance = float(0.5 * np.sum(np.abs(emp_pmf - dist.pmf)))

        row = dist.summary()
        row.update(
            {
                "n_samples": n_samples,
                "empirical_mean": emp_mean,
                "empirical_variance": emp_var,
                "empirical_min": emp_min,
                "empirical_max": emp_max,
                "abs_mean_error": abs(emp_mean - dist.mean()),
                "abs_variance_error": abs(emp_var - dist.variance()),
                "max_pmf_abs_error": max_pmf_err,
                "total_variation_distance": tv_distance,
            }
        )
        summary_rows.append(row)

        label = dist.spec.label()
        if label in {"CBD(2)", "CBD(3)", "CBD(6)", "DG(1)", "DG(1.5)", "DG(2)"}:
            pmf_curves[label] = {
                "support": [int(x) for x in sup],
                "exact_pmf": [float(p) for p in dist.pmf],
                "empirical_pmf": [float(p) for p in emp_pmf],
            }

    payload = {
        "experiment": "Experiment A — Distribution Validation",
        "seed": seed,
        "n_samples_per_distribution": n_samples,
        "runtime_seconds": time.perf_counter() - t0,
        "distributions": summary_rows,
    }
    (results_dir / "exp_a_distributions.json").write_text(json.dumps(payload, indent=2))
    (results_dir / "exp_a_pmf_curves.json").write_text(json.dumps(pmf_curves, indent=2))
    print(f"Experiment A complete in {payload['runtime_seconds']:.2f}s ({len(summary_rows)} distributions).")


if __name__ == "__main__":
    main()
