"""Unit tests for surrogate ensemble, exact 3D hypervolume, NSGA-II, and Surrogate-PPO."""

import math
import numpy as np

from research.src.correctness.pke import ModuleLWEParams
from research.src.distributions.discrete import DistributionSpec
from research.src.evaluation.metrics import evaluate_surrogate_predictions
from research.src.optimization.baselines import run_nsga2, run_random_search
from research.src.optimization.pareto import (
    compute_hypervolume_3d,
    extract_pareto_front,
)
from research.src.optimization.ppo import run_surrogate_assisted_ppo
from research.src.surrogate.dataset import DesignSpace, EvaluatedConfig, ExactEvaluator
from research.src.surrogate.models import GBTSurrogateBaseline, SurrogateMLPEnsemble


def _small_space() -> DesignSpace:
    return DesignSpace(
        N_values=[128, 256],
        k_values=[2, 3, 4],
        q_values=[2053, 3329, 6143],
        cbd_eta_values=[1, 2, 4],
        gaussian_sigma_values=[0.8, 1.5, 3.0],
    )


def test_exact_3d_hypervolume_analytical_values() -> None:
    p1 = ModuleLWEParams(256, 3, 3329, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))
    # Construct synthetic feasible record with exact known normalized coords
    # lambda = 274 -> f1 = 1 - (274 - 128)/(420 - 128) = 0.5
    # dfp = -314 -> f2 = (-314 - (-500))/(-128 - (-500)) = 0.5
    # size = 3300 -> f3 = (3300 - 600)/(6000 - 600) = 0.5
    r1 = EvaluatedConfig(
        params=p1,
        lambda_proxy_rop_log2=274.0,
        lambda_proxy_core_svp_c=250.0,
        best_attack="primal_bdd",
        best_bkz_beta=600,
        best_memory_log2=140.0,
        union_bound_log2_dfp_raw=-314.0,
        union_bound_log2_dfp_clamped=-314.0,
        deterministic_zero_failure=False,
        dfp_method="esscher_tilted_exact",
        noise_std_exact=35.0,
        pk_bytes=1200,
        ct_bytes=2100,
        total_comm_bytes=3300,
        feasible=True,
    )
    hv = compute_hypervolume_3d([r1])
    assert math.isclose(hv, 0.5 * 0.5 * 0.5, rel_tol=1e-9)


def test_surrogate_ensemble_and_gbt_smoke() -> None:
    space = _small_space()
    ev = ExactEvaluator(prefer_official_estimator=False)
    params_list = space.sample_unique_params(60, seed=11)
    records = [ev.evaluate(p) for p in params_list]
    X = space.encode_batch(params_list)
    Y = np.array([[r.lambda_proxy_rop_log2, r.union_bound_log2_dfp_clamped] for r in records])

    ens = SurrogateMLPEnsemble(input_dim=X.shape[1], ensemble_size=3, max_epochs=40, patience=10)
    ens.fit(X[:45], Y[:45], X[45:52], Y[45:52])
    pred, std = ens.predict(X[52:])
    assert pred.shape == (8, 2)
    assert std.shape == (8, 2)
    assert np.all(std >= 0.0)

    metrics = evaluate_surrogate_predictions(Y[52:], pred, std)
    assert metrics["security"]["rmse"] < 30.0

    gbt = GBTSurrogateBaseline(seed=11)
    gbt.fit(X[:45], Y[:45])
    pred_gbt = gbt.predict(X[52:])
    assert pred_gbt.shape == (8, 2)


def test_optimizers_respect_exact_budget_and_verify_pareto() -> None:
    space = _small_space()
    r_rand = run_random_search(space, budget=24, seed=5)
    r_nsga = run_nsga2(space, budget=24, seed=5, population_size=12)
    r_ppo = run_surrogate_assisted_ppo(
        space,
        budget=24,
        seed=5,
        initial_exact_warmstart=12,
        rounds=2,
        exact_verify_per_round=6,
        rl_steps_per_round=32,
        episode_length=4,
    )

    for res in (r_rand, r_nsga, r_ppo):
        assert res.exact_evals_used == 24
        assert len(res.all_evaluated) == 24
        # Every front member must be feasible and non-dominated
        front = extract_pareto_front(res.all_evaluated)
        assert len(front) == len(res.pareto_front)
        for rec in res.pareto_front:
            assert rec.feasible
            assert rec.lambda_proxy_rop_log2 >= 128.0
            assert rec.union_bound_log2_dfp_clamped <= -128.0
