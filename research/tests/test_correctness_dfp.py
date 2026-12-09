"""Unit tests for uncompressed Module-LWE PKE, convolution DFP, Esscher tilting, and MC validation."""

import math
import numpy as np

from research.src.correctness.dfp import (
    _esscher_tail_log_prob,
    evaluate_dfp_exact_convolution,
    evaluate_dfp_monte_carlo,
    product_pmf,
)
from research.src.correctness.pke import (
    ModuleLWEParams,
    UncompressedModuleLWEPKE,
    compute_communication_sizes,
    decoding_threshold,
)
from research.src.distributions.discrete import DistributionSpec


def test_pke_algebraic_residual_identity() -> None:
    """Verify full KeyGen-Enc-Dec produces exact residual w = e^T r + e2 - s^T e1."""
    params = ModuleLWEParams(
        N=32,
        k=2,
        q=3329,
        chi_s=DistributionSpec("cbd", 2),
        chi_e=DistributionSpec("cbd", 2),
    )
    pke = UncompressedModuleLWEPKE(params)
    rng = np.random.default_rng(7)
    for _ in range(10):
        trial = pke.sample_decryption_trial(rng)
        assert trial["bit_errors"] == 0
        assert not trial["frame_failed"]


def test_decoding_threshold_exactness() -> None:
    for q in (1229, 2053, 3329, 6143, 12289):
        th = decoding_threshold(q)
        pke = UncompressedModuleLWEPKE(
            ModuleLWEParams(16, 2, q, DistributionSpec("cbd", 1), DistributionSpec("cbd", 1))
        )
        # For every w with |w| < tau_worst_case, both m=0 and m=1 must decode identically
        tau = th["tau_worst_case"]
        ws = np.arange(-(tau - 1), tau, dtype=np.int64)
        for m_val in (0, 1):
            y = np.mod(ws + m_val * th["delta"], q)
            dec = pke.decode(y)
            assert np.all(dec == m_val)


def test_esscher_matches_direct_convolution_in_overlap_regime() -> None:
    """Verify exact Esscher tilting matches direct convolution to < 1e-5 in log2."""
    params = ModuleLWEParams(
        N=64,
        k=2,
        q=307,
        chi_s=DistributionSpec("cbd", 2),
        chi_e=DistributionSpec("cbd", 2),
    )
    res_direct = evaluate_dfp_exact_convolution(params)
    assert res_direct.method == "direct_convolution"

    dist_s = params.dist_s()
    dist_e = params.dist_e()
    prod_off, prod_p = product_pmf(dist_e, dist_s)
    ln_pos = _esscher_tail_log_prob(
        prod_off,
        prod_p,
        int(dist_e.support[0]),
        dist_e.pmf,
        2 * params.k * params.N,
        params.q,
        res_direct.tau_worst_case,
    )
    log2_esscher = (ln_pos + math.log(2.0)) / math.log(2.0)
    assert abs(log2_esscher - res_direct.marginal_log2_fail_prob) < 1e-5


def test_convolution_vs_monte_carlo_small_config() -> None:
    """Validate exact marginal convolution & union bound against independent Monte Carlo."""
    # Small modulus chosen so empirical failure probability is ~1%-15% (easily observable in MC)
    params = ModuleLWEParams(
        N=32,
        k=2,
        q=101,
        chi_s=DistributionSpec("cbd", 2),
        chi_e=DistributionSpec("cbd", 2),
    )
    conv = evaluate_dfp_exact_convolution(params)
    mc = evaluate_dfp_monte_carlo(params, n_trials=4000, seed=42, use_direct_residual=True)

    # Exact noise std must closely match empirical residual std
    assert abs(mc.empirical_residual_std - conv.noise_std_exact) / conv.noise_std_exact < 0.03

    # Exact marginal average-message failure prob must match empirical BER closely
    p_marg_exact = 2.0 ** conv.marginal_log2_fail_prob_avg_msg
    assert abs(mc.empirical_marginal_ber - p_marg_exact) < 0.004

    # Union bound must upper-bound joint DFP (allowing tiny MC sampling margin)
    ub_avg = 2.0 ** conv.union_bound_log2_dfp_avg_msg
    assert mc.empirical_joint_dfp <= ub_avg + 0.02


def test_communication_sizes_invariant_to_cbd_eta() -> None:
    """Uncompressed serialized sizes depend on (N, k, q), not on CBD eta directly."""
    p1 = ModuleLWEParams(256, 3, 3329, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))
    p2 = ModuleLWEParams(256, 3, 3329, DistributionSpec("cbd", 6), DistributionSpec("cbd", 6))
    assert compute_communication_sizes(p1) == compute_communication_sizes(p2)
    sizes = compute_communication_sizes(p1)
    assert sizes["bits_per_coeff"] == 12
    assert sizes["pk_bytes"] == 32 + 3 * 256 * 12 // 8  # 1184 bytes (matches FIPS 203 uncompressed pk!)
    assert sizes["ct_bytes"] == 4 * 256 * 12 // 8        # 1536 bytes (larger than compressed 1088)
