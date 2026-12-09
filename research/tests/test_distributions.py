"""Unit tests for CBD and Discrete Gaussian distributions."""

import math
import numpy as np
import pytest

from research.src.distributions.discrete import (
    CenteredBinomialDistribution,
    DiscreteGaussianDistribution,
    DistributionSpec,
    make_distribution,
)


@pytest.mark.parametrize("eta", [1, 2, 3, 4, 6])
def test_cbd_exact_moments_and_support(eta: int) -> None:
    dist = CenteredBinomialDistribution(eta)
    assert dist.support_bounds() == (-eta, eta)
    assert len(dist.support) == 2 * eta + 1
    assert math.isclose(float(np.sum(dist.pmf)), 1.0, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(dist.mean(), 0.0, abs_tol=1e-14)
    assert math.isclose(dist.variance(), eta / 2.0, rel_tol=1e-12)
    # Symmetry
    assert np.allclose(dist.pmf, dist.pmf[::-1], atol=1e-15)


def test_cbd_empirical_sampling_matches_pmf() -> None:
    dist = CenteredBinomialDistribution(3)
    rng = np.random.default_rng(12345)
    samples = dist.sample(200_000, rng)
    assert abs(float(np.mean(samples))) < 0.015
    assert abs(float(np.var(samples)) - 1.5) < 0.02
    # Empirical PMF agreement
    for x, p_true in zip(dist.support, dist.pmf):
        p_emp = float(np.mean(samples == x))
        assert abs(p_emp - p_true) < 0.005


@pytest.mark.parametrize("sigma", [0.6, 1.0, 2.0, 3.5])
def test_discrete_gaussian_exact_pmf_and_truncation(sigma: float) -> None:
    dist = DiscreteGaussianDistribution(sigma, tail_sigma_mult=12.0)
    assert math.isclose(float(np.sum(dist.pmf)), 1.0, abs_tol=1e-14)
    assert math.isclose(dist.mean(), 0.0, abs_tol=1e-14)
    assert np.allclose(dist.pmf, dist.pmf[::-1], atol=1e-15)
    assert dist.omitted_tail_upper_bound < 1e-28
    # Discrete variance differs slightly from continuous sigma^2 for small sigma
    if sigma >= 1.5:
        assert abs(dist.std() - sigma) < 1e-4
    else:
        assert dist.std() > 0.0


def test_discrete_gaussian_empirical_sampling() -> None:
    dist = DiscreteGaussianDistribution(1.5, tail_sigma_mult=12.0)
    rng = np.random.default_rng(99)
    samples = dist.sample(150_000, rng)
    assert abs(float(np.mean(samples))) < 0.02
    assert abs(float(np.var(samples)) - dist.variance()) < 0.03
    p0_emp = float(np.mean(samples == 0))
    p0_true = dist.pmf_dict()[0]
    assert abs(p0_emp - p0_true) < 0.005


def test_make_distribution_factory() -> None:
    d1 = make_distribution(DistributionSpec("cbd", 2))
    assert isinstance(d1, CenteredBinomialDistribution)
    d2 = make_distribution({"family": "discrete_gaussian", "param": 1.25})
    assert isinstance(d2, DiscreteGaussianDistribution)
    with pytest.raises(ValueError):
        make_distribution(DistributionSpec("unsupported", 1.0))
