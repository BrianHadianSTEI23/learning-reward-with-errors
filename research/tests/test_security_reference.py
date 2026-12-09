"""Unit tests for security estimation and ML-KEM reference validation."""

from research.src.correctness.pke import ModuleLWEParams
from research.src.distributions.discrete import DistributionSpec
from research.src.security.estimator import estimate_security
from research.src.security.reference import validate_ml_kem_references


def test_ml_kem_768_reference_validation() -> None:
    report = validate_ml_kem_references()
    r768 = report["ML-KEM-768"]
    assert r768["fips203_size_validation"]["matches_fips203_pk"] is True
    assert r768["fips203_size_validation"]["matches_fips203_ct"] is True
    # Core-SVP classical for ML-KEM-768 is published around ~180-183 bits (Kyber spec Table 4)
    assert 170.0 <= r768["estimated_core_svp_c"] <= 192.0
    # Uncompressed DFP is far lower than compressed ML-KEM-768 DFR (~2^-164.8)
    assert r768["uncompressed_union_bound_log2_dfp"] < -250.0


def test_security_monotonicity_in_rank_and_noise() -> None:
    p_low_k = ModuleLWEParams(256, 2, 3329, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))
    p_high_k = ModuleLWEParams(256, 3, 3329, DistributionSpec("cbd", 2), DistributionSpec("cbd", 2))
    s_low = estimate_security(p_low_k)
    s_high = estimate_security(p_high_k)
    assert s_high.lambda_proxy_rop_log2 > s_low.lambda_proxy_rop_log2 + 40.0

    p_narrow = ModuleLWEParams(256, 3, 3329, DistributionSpec("discrete_gaussian", 0.6), DistributionSpec("discrete_gaussian", 0.6))
    p_wide = ModuleLWEParams(256, 3, 3329, DistributionSpec("discrete_gaussian", 2.5), DistributionSpec("discrete_gaussian", 2.5))
    assert estimate_security(p_wide).lambda_proxy_rop_log2 > estimate_security(p_narrow).lambda_proxy_rop_log2


def test_unsupported_distribution_handled_explicitly() -> None:
    p_bad = ModuleLWEParams(128, 2, 3329, DistributionSpec("uniform_fake", 2), DistributionSpec("cbd", 2))
    res = estimate_security(p_bad)
    assert res.supported is False
    assert res.unsupported_reason is not None
