"""Discrete probability distributions for experimental Module-LWE constructions.

Implements:
  1. Centered Binomial Distribution (CBD_eta):
     X = sum_{i=1}^eta B_i - sum_{i=1}^eta B'_i,  B_i, B'_i ~ Bernoulli(1/2) i.i.d.
     Exact support: {-eta, ..., eta}, E[X] = 0, Var(X) = eta / 2.

  2. Discrete Gaussian Distribution (D_{Z, sigma}):
     P(X = x) = exp(-x^2 / (2 sigma^2)) / sum_{z in Z} exp(-z^2 / (2 sigma^2)).
     Computed over finite symmetric truncation support {-B, ..., B} with
     B = ceil(tail_sigma_mult * sigma), explicitly reporting the bounded omitted
     tail mass so the discrete truncation is transparent and never conflated
     with a continuous Gaussian density.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
from scipy.special import comb, erfc


@dataclass(frozen=True)
class DistributionSpec:
    """Serializable specification of a discrete noise or secret distribution."""

    family: str  # "cbd" or "discrete_gaussian"
    param: float  # eta (integer >= 1) for CBD, sigma (> 0) for Discrete Gaussian
    tail_sigma_mult: float = 12.0

    def label(self) -> str:
        if self.family == "cbd":
            return f"CBD({int(self.param)})"
        if self.family == "discrete_gaussian":
            return f"DG({self.param:g})"
        return f"{self.family}({self.param})"

    def to_dict(self) -> Dict[str, object]:
        return {
            "family": self.family,
            "param": int(self.param) if self.family == "cbd" else float(self.param),
            "tail_sigma_mult": float(self.tail_sigma_mult),
            "label": self.label(),
        }


class DiscreteDistribution(ABC):
    """Base class for symmetric integer-valued distributions on Z."""

    @property
    @abstractmethod
    def spec(self) -> DistributionSpec:
        """Return immutable distribution specification."""

    @property
    @abstractmethod
    def support(self) -> np.ndarray:
        """Sorted integer support array."""

    @property
    @abstractmethod
    def pmf(self) -> np.ndarray:
        """Probability mass function aligned with `support`."""

    @abstractmethod
    def sample(self, size: Tuple[int, ...] | int, rng: np.random.Generator) -> np.ndarray:
        """Draw independent integer samples from the exact distribution."""

    def mean(self) -> float:
        return float(np.sum(self.support * self.pmf))

    def variance(self) -> float:
        mu = self.mean()
        return float(np.sum(((self.support - mu) ** 2) * self.pmf))

    def std(self) -> float:
        return math.sqrt(max(0.0, self.variance()))

    def shannon_entropy_bits(self) -> float:
        p = self.pmf[self.pmf > 0.0]
        return float(-np.sum(p * np.log2(p)))

    def min_entropy_bits(self) -> float:
        return float(-math.log2(float(np.max(self.pmf))))

    def support_bounds(self) -> Tuple[int, int]:
        return int(self.support[0]), int(self.support[-1])

    def pmf_dict(self) -> Dict[int, float]:
        return {int(x): float(p) for x, p in zip(self.support, self.pmf)}

    def summary(self) -> Dict[str, object]:
        lo, hi = self.support_bounds()
        return {
            "spec": self.spec.to_dict(),
            "support_min": lo,
            "support_max": hi,
            "support_size": int(len(self.support)),
            "mean": self.mean(),
            "variance": self.variance(),
            "std": self.std(),
            "shannon_entropy_bits": self.shannon_entropy_bits(),
            "min_entropy_bits": self.min_entropy_bits(),
        }


class CenteredBinomialDistribution(DiscreteDistribution):
    """Centered Binomial Distribution CBD_eta.

    X = sum_{i=1}^eta B_i - sum_{i=1}^eta B'_i  where B_i, B'_i ~ Bernoulli(1/2).
    Equivalently X = Y - eta where Y ~ Binomial(2*eta, 1/2).
    """

    def __init__(self, eta: int) -> None:
        if not isinstance(eta, (int, np.integer)) or int(eta) < 1:
            raise ValueError(f"CBD parameter eta must be an integer >= 1, got {eta!r}")
        self.eta = int(eta)
        self._spec = DistributionSpec(family="cbd", param=float(self.eta))
        self._support = np.arange(-self.eta, self.eta + 1, dtype=np.int64)
        k_vals = np.arange(0, 2 * self.eta + 1, dtype=np.int64)
        # Exact binomial probabilities C(2*eta, k) * 2^(-2*eta)
        probs = comb(2 * self.eta, k_vals, exact=False) * (2.0 ** (-2 * self.eta))
        probs = probs / np.sum(probs)
        self._pmf = probs.astype(np.float64)

    @property
    def spec(self) -> DistributionSpec:
        return self._spec

    @property
    def support(self) -> np.ndarray:
        return self._support

    @property
    def pmf(self) -> np.ndarray:
        return self._pmf

    def analytic_variance(self) -> float:
        return self.eta / 2.0

    def sample(self, size: Tuple[int, ...] | int, rng: np.random.Generator) -> np.ndarray:
        """Exact sampling directly from the Bernoulli difference definition."""
        shape = (size,) if isinstance(size, int) else tuple(size)
        b1 = rng.integers(0, 2, size=shape + (self.eta,), dtype=np.int64).sum(axis=-1)
        b2 = rng.integers(0, 2, size=shape + (self.eta,), dtype=np.int64).sum(axis=-1)
        return (b1 - b2).astype(np.int64)


class DiscreteGaussianDistribution(DiscreteDistribution):
    """Exact truncated discrete Gaussian distribution on Z.

    P(X = x) = exp(-x^2 / (2 sigma^2)) / Z_B  for x in {-B, ..., B},
    where B = max(1, ceil(tail_sigma_mult * sigma)).

    Unlike a continuous Gaussian approximation, this computes the exact discrete
    normalization constant Z = sum_{z in Z} exp(-z^2 / (2 sigma^2)) over the
    symmetric integer lattice up to B, and explicitly bounds the omitted tail mass
    P(|X| > B) <= erfc(B / (sqrt(2) * sigma)) + 2 * exp(-B^2 / (2 * sigma^2)) / Z_B.
    """

    def __init__(self, sigma: float, tail_sigma_mult: float = 12.0) -> None:
        sigma = float(sigma)
        tail_sigma_mult = float(tail_sigma_mult)
        if sigma <= 0.0 or not math.isfinite(sigma):
            raise ValueError(f"Discrete Gaussian sigma must be finite and > 0, got {sigma!r}")
        if tail_sigma_mult < 4.0:
            raise ValueError(f"tail_sigma_mult must be >= 4.0 for accurate truncation, got {tail_sigma_mult}")
        self.sigma = sigma
        self.tail_sigma_mult = tail_sigma_mult
        self._spec = DistributionSpec(
            family="discrete_gaussian",
            param=self.sigma,
            tail_sigma_mult=self.tail_sigma_mult,
        )
        bound = max(1, int(math.ceil(tail_sigma_mult * sigma)))
        self.truncation_bound = bound
        self._support = np.arange(-bound, bound + 1, dtype=np.int64)

        # Compute unnormalized weights in log-domain for numerical stability
        log_w = -(self._support.astype(np.float64) ** 2) / (2.0 * (sigma ** 2))
        log_w -= np.max(log_w)
        weights = np.exp(log_w)
        self.normalization_constant = float(np.sum(weights))
        self._pmf = (weights / self.normalization_constant).astype(np.float64)
        self._cdf = np.cumsum(self._pmf)
        self._cdf[-1] = 1.0

        # Upper bound on omitted infinite-integer tail probability
        # sum_{x > B} exp(-x^2/(2s^2)) <= exp(-B^2/(2s^2)) + int_B^inf exp(-t^2/(2s^2)) dt
        # = exp(-B^2/(2s^2)) + s * sqrt(pi/2) * erfc(B / (sqrt(2)*s))
        half_tail_weight = math.exp(-(bound ** 2) / (2.0 * sigma ** 2)) + (
            sigma * math.sqrt(math.pi / 2.0) * float(erfc(bound / (math.sqrt(2.0) * sigma)))
        )
        self.omitted_tail_upper_bound = float(2.0 * half_tail_weight / self.normalization_constant)

    @property
    def spec(self) -> DistributionSpec:
        return self._spec

    @property
    def support(self) -> np.ndarray:
        return self._support

    @property
    def pmf(self) -> np.ndarray:
        return self._pmf

    def sample(self, size: Tuple[int, ...] | int, rng: np.random.Generator) -> np.ndarray:
        """Exact inverse-CDF sampling from the discrete PMF."""
        shape = (size,) if isinstance(size, int) else tuple(size)
        u = rng.random(size=shape)
        idx = np.searchsorted(self._cdf, u, side="right")
        idx = np.clip(idx, 0, len(self._support) - 1)
        return self._support[idx].astype(np.int64)

    def summary(self) -> Dict[str, object]:
        base = super().summary()
        base["sigma_parameter"] = self.sigma
        base["actual_discrete_std"] = self.std()
        base["truncation_bound"] = self.truncation_bound
        base["omitted_tail_upper_bound"] = self.omitted_tail_upper_bound
        return base


def make_distribution(spec: DistributionSpec | Dict[str, object]) -> DiscreteDistribution:
    """Instantiate a DiscreteDistribution from a DistributionSpec or dict."""
    if isinstance(spec, dict):
        spec = DistributionSpec(
            family=str(spec["family"]),
            param=float(spec["param"]),
            tail_sigma_mult=float(spec.get("tail_sigma_mult", 12.0)),
        )
    if spec.family == "cbd":
        eta_int = int(round(spec.param))
        if abs(spec.param - eta_int) > 1e-9 or eta_int < 1:
            raise ValueError(f"CBD requires positive integer eta, got {spec.param}")
        return CenteredBinomialDistribution(eta=eta_int)
    if spec.family == "discrete_gaussian":
        return DiscreteGaussianDistribution(
            sigma=float(spec.param),
            tail_sigma_mult=float(spec.tail_sigma_mult),
        )
    raise ValueError(f"Unsupported distribution family: {spec.family!r}")
