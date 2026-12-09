"""Exact discrete convolution DFP evaluator and Monte Carlo validator.

Derivation of coefficient-level decryption noise in R_q = Z_q[X]/(X^N + 1):
  The decryption residual is w = e^T r + e_2 - s^T e_1 in R_q, where:
    - s, r have kN i.i.d. coefficients from chi_s (symmetric around 0),
    - e, e_1 have kN i.i.d. coefficients from chi_e (symmetric around 0),
    - e_2 has N i.i.d. coefficients from chi_e.

  In R_q = Z_q[X]/(X^N + 1), for each fixed coefficient index j in {0, ..., N-1},
  the negacyclic convolution (a * b)_j = sum_{i=0}^j a_i b_{j-i} - sum_{i=j+1}^{N-1} a_i b_{N+j-i}
  uses each coefficient of a once and each coefficient of b once (bijection on {0, ..., N-1}).
  Hence for any fixed j, the 2*k*N product terms in (e^T r - s^T e_1)_j plus (e_2)_j are
  mutually independent. Because chi_s and chi_e are symmetric about 0, negating a product
  preserves its distribution, so the exact marginal distribution of w_j (before mod q) is:

      P_{w_j} = (P_{U * V})^{* (2 k N)} * P_{chi_e},   U ~ chi_e, V ~ chi_s.

  Across distinct indices j != j', w_j and w_{j'} share the same secret/error polynomials
  and are dependent. Therefore:
    - Marginal failure probability: p_marg = Pr(|w_0|_q >= tau) (exact via convolution).
    - Union-bound DFP upper bound:  DFP_UB = N * p_marg >= DFP_exact.

  Numerical stability for ultra-small probabilities (down to 2^-10000):
    Direct non-negative convolution avoids FFT cancellation (1e-16 floor).
    When the tail probability drops below float64 safe precision (~1e-120), we use
    an EXACT Esscher exponential tilting transform Q_theta(z) = P(z) exp(theta z) / M(theta),
    for which Q_theta^{*m}(x) = P^{*m}(x) exp(theta x) / M(theta)^m is an exact algebraic
    identity. Choosing theta* so the tilted mean equals tau shifts the tail mass to O(1),
    eliminating float64 underflow while keeping exact discrete probability accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
from scipy.signal import fftconvolve

from research.src.correctness.pke import (
    ModuleLWEParams,
    UncompressedModuleLWEPKE,
    decoding_threshold,
)
from research.src.distributions.discrete import DiscreteDistribution


@dataclass(frozen=True)
class DFPEvaluationResult:
    """Structured output clearly distinguishing marginal, union-bound, and method."""

    params: ModuleLWEParams
    tau_worst_case: int
    marginal_log2_fail_prob: float        # log2 Pr(|w_0|_q >= tau_worst_case)
    marginal_log2_fail_prob_avg_msg: float  # log2 Pr_{m_0 in {0,1}}(Decode(y_0) != m_0)
    union_bound_log2_dfp: float           # log2(min(1, N * Pr(|w_0|_q >= tau_wc)))
    union_bound_log2_dfp_avg_msg: float   # log2(min(1, N * p_marg_avg_msg))
    union_bound_dfp: float                # min(1.0, 2**union_bound_log2_dfp) (0.0 if underflows float64)
    noise_std_exact: float                # Exact std(w_j) before mod q
    max_possible_residual: int            # Support maximum of |w_j| before mod q
    deterministic_zero_failure: bool      # True iff max_possible_residual < tau_wc
    method: str                           # "direct_convolution", "esscher_tilted_exact", or "deterministic_zero"

    def to_dict(self) -> Dict[str, object]:
        return {
            "tau_worst_case": self.tau_worst_case,
            "marginal_log2_fail_prob": self.marginal_log2_fail_prob,
            "marginal_log2_fail_prob_avg_msg": self.marginal_log2_fail_prob_avg_msg,
            "union_bound_log2_dfp": self.union_bound_log2_dfp,
            "union_bound_log2_dfp_avg_msg": self.union_bound_log2_dfp_avg_msg,
            "union_bound_dfp": self.union_bound_dfp,
            "noise_std_exact": self.noise_std_exact,
            "max_possible_residual": self.max_possible_residual,
            "deterministic_zero_failure": self.deterministic_zero_failure,
            "method": self.method,
        }


@dataclass(frozen=True)
class MonteCarloDFPResult:
    """Independent Monte Carlo estimate of joint DFP and marginal bit-error rate."""

    n_trials: int
    frame_failures: int
    bit_failures: int
    total_bits: int
    empirical_joint_dfp: float
    empirical_joint_dfp_ci95: Tuple[float, float]
    empirical_marginal_ber: float
    empirical_residual_std: float
    seed: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_trials": self.n_trials,
            "frame_failures": self.frame_failures,
            "bit_failures": self.bit_failures,
            "total_bits": self.total_bits,
            "empirical_joint_dfp": self.empirical_joint_dfp,
            "empirical_joint_dfp_ci95": list(self.empirical_joint_dfp_ci95),
            "empirical_marginal_ber": self.empirical_marginal_ber,
            "empirical_residual_std": self.empirical_residual_std,
            "seed": self.seed,
        }


def product_pmf(dist_a: DiscreteDistribution, dist_b: DiscreteDistribution) -> Tuple[int, np.ndarray]:
    """Compute exact PMF of Z = U * V for independent U ~ dist_a, V ~ dist_b.

    Returns (offset, pmf) where pmf[i] = P(Z = offset + i).
    """
    sup_a, p_a = dist_a.support, dist_a.pmf
    sup_b, p_b = dist_b.support, dist_b.pmf

    prods = np.outer(sup_a, sup_b).ravel()
    probs = np.outer(p_a, p_b).ravel()
    min_val = int(np.min(prods))
    max_val = int(np.max(prods))

    pmf = np.zeros(max_val - min_val + 1, dtype=np.float64)
    np.add.at(pmf, prods - min_val, probs)
    pmf /= np.sum(pmf)
    return min_val, pmf


def _trim_pmf(offset: int, pmf: np.ndarray, threshold: float = 1e-305) -> Tuple[int, np.ndarray]:
    """Trim negligible leading/trailing entries strictly below threshold."""
    nz = np.flatnonzero(pmf >= threshold)
    if len(nz) == 0:
        idx = int(np.argmax(pmf))
        return offset + idx, pmf[idx : idx + 1].copy()
    lo, hi = int(nz[0]), int(nz[-1])
    return offset + lo, pmf[lo : hi + 1].copy()


def _fast_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact non-negative linear convolution using direct ops for small arrays and FFT for large."""
    if len(a) * len(b) <= 250_000:
        return np.convolve(a, b)
    out = fftconvolve(a, b, mode="full")
    # Clamp sub-machine-epsilon negative FFT ringing to zero
    np.maximum(out, 0.0, out=out)
    return out


def convolve_power_direct(
    offset: int,
    pmf: np.ndarray,
    power: int,
    trim_threshold: float = 1e-18,
) -> Tuple[int, np.ndarray]:
    """Compute `power`-fold discrete convolution via binary exponentiation.

    Uses direct linear convolution for small arrays and FFT convolution for large
    arrays. For ultra-small tails (< 1e-10), callers use Esscher exponential tilting
    so the convolved tilted mass at the threshold is O(1) >> 1e-15 (FFT floor),
    preserving high relative precision down to 2^-10000 in milliseconds.
    """
    if power == 0:
        return 0, np.array([1.0], dtype=np.float64)
    res_off, res_pmf = 0, np.array([1.0], dtype=np.float64)
    base_off, base_pmf = _trim_pmf(offset, pmf, trim_threshold)

    p = int(power)
    while p > 0:
        if p & 1:
            res_pmf = _fast_convolve(res_pmf, base_pmf)
            res_off = res_off + base_off
            res_off, res_pmf = _trim_pmf(res_off, res_pmf, trim_threshold)
        p >>= 1
        if p > 0:
            base_pmf = _fast_convolve(base_pmf, base_pmf)
            base_off = base_off + base_off
            base_off, base_pmf = _trim_pmf(base_off, base_pmf, trim_threshold)
    return res_off, res_pmf


def _logsumexp_1d(log_vals: np.ndarray) -> float:
    if len(log_vals) == 0:
        return -math.inf
    m = float(np.max(log_vals))
    if not math.isfinite(m):
        return -math.inf
    return m + math.log(float(np.sum(np.exp(log_vals - m))))


def _solve_esscher_tilt(
    prod_support: np.ndarray,
    prod_pmf: np.ndarray,
    e2_support: np.ndarray,
    e2_pmf: np.ndarray,
    m_terms: int,
    target_mean: float,
) -> float:
    """Find theta > 0 solving m_terms * E_{Q_theta}[Z] + E_{Q_theta}[E2] = target_mean."""
    max_possible = m_terms * float(prod_support[-1]) + float(e2_support[-1])
    if target_mean >= max_possible:
        return 0.0

    def tilted_moments(theta: float) -> Tuple[float, float]:
        # Product term
        lp1 = np.log(np.maximum(prod_pmf, 1e-320)) + theta * prod_support
        lp1 -= np.max(lp1)
        w1 = np.exp(lp1)
        w1 /= np.sum(w1)
        mu1 = float(np.sum(w1 * prod_support))
        var1 = float(np.sum(w1 * ((prod_support - mu1) ** 2)))

        # e2 term
        lp2 = np.log(np.maximum(e2_pmf, 1e-320)) + theta * e2_support
        lp2 -= np.max(lp2)
        w2 = np.exp(lp2)
        w2 /= np.sum(w2)
        mu2 = float(np.sum(w2 * e2_support))
        var2 = float(np.sum(w2 * ((e2_support - mu2) ** 2)))

        return m_terms * mu1 + mu2, m_terms * var1 + var2

    # Bracket and Newton-bisection hybrid
    lo, hi = 0.0, 1.0
    while hi < 100.0:
        mu_hi, _ = tilted_moments(hi)
        if mu_hi >= target_mean:
            break
        hi *= 2.0

    theta = min(hi * 0.5, target_mean / max(1e-9, m_terms * float(np.sum(prod_pmf * (prod_support ** 2)))))
    theta = max(lo, min(hi, theta))
    for _ in range(40):
        mu, var = tilted_moments(theta)
        err = mu - target_mean
        if abs(err) < 1e-6:
            break
        if err < 0:
            lo = theta
        else:
            hi = theta
        if var > 1e-12:
            cand = theta - err / var
            if lo < cand < hi:
                theta = cand
            else:
                theta = 0.5 * (lo + hi)
        else:
            theta = 0.5 * (lo + hi)
    return theta


def _esscher_tail_log_prob(
    prod_offset: int,
    prod_pmf: np.ndarray,
    e2_offset: int,
    e2_pmf: np.ndarray,
    m_terms: int,
    q: int,
    threshold_lo: int,
) -> float:
    """Exact log(Pr(w_j >= threshold_lo and |w_j|_q >= threshold_lo)) via Esscher tilting.

    Uses the exact identity:
        log P(W = x) = log Q_theta(W = x) + m * log M_Z(theta) + log M_{E2}(theta) - theta * x
    where Q_theta is centered near `threshold_lo`, so Q_theta(W = x) = O(1) near the tail
    and never underflows float64 even when P(W >= threshold_lo) ~ 2^-5000.
    """
    prod_sup = prod_offset + np.arange(len(prod_pmf), dtype=np.int64)
    e2_sup = e2_offset + np.arange(len(e2_pmf), dtype=np.int64)

    theta = _solve_esscher_tilt(prod_sup, prod_pmf, e2_sup, e2_pmf, m_terms, float(threshold_lo))

    # Log MGFs
    lp1 = np.log(np.maximum(prod_pmf, 1e-320)) + theta * prod_sup
    log_M1 = _logsumexp_1d(lp1)
    q1 = np.exp(lp1 - log_M1)

    lp2 = np.log(np.maximum(e2_pmf, 1e-320)) + theta * e2_sup
    log_M2 = _logsumexp_1d(lp2)
    q2 = np.exp(lp2 - log_M2)

    # Fast convolution of the tilted distributions (tilted mass near threshold_lo is O(1) >> 1e-15)
    w_off, w_q = convolve_power_direct(prod_offset, q1, m_terms, trim_threshold=1e-18)
    w_q = _fast_convolve(w_q, q2)
    w_off = w_off + e2_offset
    w_off, w_q = _trim_pmf(w_off, w_q, threshold=1e-18)

    xs = w_off + np.arange(len(w_q), dtype=np.int64)
    r_mod = np.mod(xs, q)
    abs_mod = np.minimum(r_mod, q - r_mod)
    # Exclude sub-1e-14 FFT noise floor points far in the tilted tail
    mask = (xs >= threshold_lo) & (abs_mod >= threshold_lo) & (w_q > 1e-14)
    if not np.any(mask):
        return -math.inf

    log_probs = np.log(w_q[mask]) + m_terms * log_M1 + log_M2 - theta * xs[mask]
    return _logsumexp_1d(log_probs)


def evaluate_dfp_exact_convolution(params: ModuleLWEParams) -> DFPEvaluationResult:
    """Evaluate exact marginal failure probability and union-bound DFP upper bound.

    Clearly separates:
      - Exact marginal coefficient failure probability Pr(|w_0|_q >= tau)
      - Union-bound DFP upper bound DFP_UB = min(1, N * Pr(|w_0|_q >= tau))
      (never presented as an exact joint DFP).
    """
    dist_s = params.dist_s()
    dist_e = params.dist_e()
    thresh = decoding_threshold(params.q)
    tau_wc = thresh["tau_worst_case"]

    m_terms = 2 * params.k * params.N
    prod_off, prod_p = product_pmf(dist_e, dist_s)
    e2_off = int(dist_e.support[0])
    e2_p = dist_e.pmf

    var_uv = dist_e.variance() * dist_s.variance()
    noise_var = m_terms * var_uv + dist_e.variance()
    noise_std = math.sqrt(max(0.0, noise_var))

    max_uv = int(max(abs(prod_off), abs(prod_off + len(prod_p) - 1)))
    max_e2 = int(max(abs(e2_off), abs(e2_off + len(e2_p) - 1)))
    max_possible = m_terms * max_uv + max_e2

    # Deterministic zero failure check: support strictly inside decoding region
    if max_possible < tau_wc:
        return DFPEvaluationResult(
            params=params,
            tau_worst_case=tau_wc,
            marginal_log2_fail_prob=-math.inf,
            marginal_log2_fail_prob_avg_msg=-math.inf,
            union_bound_log2_dfp=-math.inf,
            union_bound_log2_dfp_avg_msg=-math.inf,
            union_bound_dfp=0.0,
            noise_std_exact=noise_std,
            max_possible_residual=max_possible,
            deterministic_zero_failure=True,
            method="deterministic_zero",
        )

    # Switch to exact Esscher tilting whenever z_score > 6.0 (tail < ~2e-9), so
    # direct/FFT convolution is only used where tail probabilities are >> 1e-15 (FFT floor),
    # while Esscher tilting handles all deep tails down to 2^-10000 with ~12 digits of precision.
    z_score = tau_wc / max(noise_std, 1e-12)
    use_esscher = z_score > 6.0

    if not use_esscher:
        w_off, w_pmf = convolve_power_direct(prod_off, prod_p, m_terms, trim_threshold=1e-18)
        w_pmf = _fast_convolve(w_pmf, e2_p)
        w_off = w_off + e2_off
        xs = w_off + np.arange(len(w_pmf), dtype=np.int64)

        # Exact mod-q centered representative
        r_mod = np.mod(xs, params.q)
        half = params.q // 2
        w_centered = np.where(r_mod > half, r_mod - params.q, r_mod)
        abs_centered = np.abs(w_centered)

        # Worst-case symmetric threshold event |w_j|_q >= tau_wc
        p_wc = float(np.sum(w_pmf[abs_centered >= tau_wc]))

        # Exact message-averaged failure event over m_j in {0, 1}
        fail_m0 = (w_centered < thresh["m0_safe_lo"]) | (w_centered > thresh["m0_safe_hi"])
        fail_m1 = (w_centered < thresh["m1_safe_lo"]) | (w_centered > thresh["m1_safe_hi"])
        p_m0 = float(np.sum(w_pmf[fail_m0]))
        p_m1 = float(np.sum(w_pmf[fail_m1]))
        p_avg = 0.5 * (p_m0 + p_m1)

        if p_wc > 1e-10:
            log2_marg_wc = math.log2(p_wc)
            log2_marg_avg = math.log2(p_avg) if p_avg > 0.0 else -math.inf
            method = "direct_convolution"
        else:
            use_esscher = True

    if use_esscher:
        # Exact symmetric two-sided tail via Esscher tilting
        # By exact symmetry P(W = x) = P(W = -x):
        #   Pr(|W|_q >= tau_wc) = 2 * Pr(W >= tau_wc and |W|_q >= tau_wc)
        ln_pos_wc = _esscher_tail_log_prob(prod_off, prod_p, e2_off, e2_p, m_terms, params.q, tau_wc)
        log2_marg_wc = (ln_pos_wc + math.log(2.0)) / math.log(2.0) if math.isfinite(ln_pos_wc) else -math.inf

        # For uniform message averaging:
        # m0 fails for |w| >= m0_hi + 1 (two-sided symmetric)
        # m1 fails for w >= m1_hi + 1 (right) or w <= m1_lo - 1 (left, equals right tail at |m1_lo|+1)
        ln_m0_pos = _esscher_tail_log_prob(
            prod_off, prod_p, e2_off, e2_p, m_terms, params.q, thresh["m0_safe_hi"] + 1
        )
        ln_m1_pos_r = _esscher_tail_log_prob(
            prod_off, prod_p, e2_off, e2_p, m_terms, params.q, thresh["m1_safe_hi"] + 1
        )
        ln_m1_pos_l = _esscher_tail_log_prob(
            prod_off, prod_p, e2_off, e2_p, m_terms, params.q, abs(thresh["m1_safe_lo"]) + 1
        )
        # p_avg = 0.5 * (2*p_m0_pos + p_m1_r + p_m1_l)
        terms = []
        if math.isfinite(ln_m0_pos):
            terms.append(ln_m0_pos)
        if math.isfinite(ln_m1_pos_r):
            terms.append(ln_m1_pos_r - math.log(2.0))
        if math.isfinite(ln_m1_pos_l):
            terms.append(ln_m1_pos_l - math.log(2.0))
        ln_avg = _logsumexp_1d(np.array(terms, dtype=np.float64)) if terms else -math.inf
        log2_marg_avg = ln_avg / math.log(2.0) if math.isfinite(ln_avg) else -math.inf
        method = "esscher_tilted_exact"

    log2_N = math.log2(params.N)
    ub_log2_wc = min(0.0, log2_marg_wc + log2_N) if math.isfinite(log2_marg_wc) else -math.inf
    ub_log2_avg = min(0.0, log2_marg_avg + log2_N) if math.isfinite(log2_marg_avg) else -math.inf
    ub_dfp = (2.0 ** ub_log2_wc) if (math.isfinite(ub_log2_wc) and ub_log2_wc > -1020.0) else 0.0

    return DFPEvaluationResult(
        params=params,
        tau_worst_case=tau_wc,
        marginal_log2_fail_prob=log2_marg_wc,
        marginal_log2_fail_prob_avg_msg=log2_marg_avg,
        union_bound_log2_dfp=ub_log2_wc,
        union_bound_log2_dfp_avg_msg=ub_log2_avg,
        union_bound_dfp=ub_dfp,
        noise_std_exact=noise_std,
        max_possible_residual=max_possible,
        deterministic_zero_failure=False,
        method=method,
    )


def evaluate_dfp_monte_carlo(
    params: ModuleLWEParams,
    n_trials: int = 2000,
    seed: int = 42,
    use_direct_residual: bool = True,
) -> MonteCarloDFPResult:
    """Independent Monte Carlo validation of joint DFP and marginal bit-error rate.

    If `use_direct_residual` is False, executes the complete KeyGen-Enc-Dec PKE
    pipeline including matrix-vector multiplications with A.
    If `use_direct_residual` is True, samples (s, e, r, e1, e2) independently and
    computes the exact ring residual w = e^T r + e2 - s^T e1 in R_q (algebraically
    identical to full PKE decryption, verified in unit tests) for higher throughput.
    """
    rng = np.random.default_rng(seed)
    pke = UncompressedModuleLWEPKE(params)
    dist_s = pke.dist_s
    dist_e = pke.dist_e
    thresh = pke.thresh
    delta = thresh["delta"]
    lo_dec1 = thresh["decode1_lo"]
    hi_dec1 = thresh["decode1_hi"]

    frame_failures = 0
    bit_failures = 0
    sum_sq_w = 0.0
    total_bits = n_trials * params.N

    if not use_direct_residual:
        for _ in range(n_trials):
            res = pke.sample_decryption_trial(rng)
            bit_failures += int(res["bit_errors"])
            if bool(res["frame_failed"]):
                frame_failures += 1
            w = res["residual"]
            sum_sq_w += float(np.sum(w.astype(np.float64) ** 2))
    else:
        # Vectorized batch evaluation using exact negacyclic multiplication via integer FFT/direct
        # For exact integer arithmetic without float rounding, use batched int64 convolution.
        # Note: For N <= 256 and moderate k, direct polynomial inner products in numpy are exact.
        p = params
        for _ in range(n_trials):
            s = dist_s.sample((p.k, p.N), rng)
            e = dist_e.sample((p.k, p.N), rng)
            r = dist_s.sample((p.k, p.N), rng)
            e1 = dist_e.sample((p.k, p.N), rng)
            e2 = dist_e.sample((p.N,), rng)
            m = rng.integers(0, 2, size=p.N, dtype=np.int64)

            acc = e2.copy()
            for i in range(p.k):
                # e[i] * r[i] - s[i] * e1[i] mod (X^N + 1)
                er = np.convolve(e[i], r[i])
                se = np.convolve(s[i], e1[i])
                diff = er - se
                acc += diff[: p.N]
                if len(diff) > p.N:
                    acc[: len(diff) - p.N] -= diff[p.N :]

            y = np.mod(acc + m * delta, p.q)
            m_hat = ((y >= lo_dec1) & (y <= hi_dec1)).astype(np.int64)
            errs = int(np.sum(m_hat != m))
            bit_failures += errs
            if errs > 0:
                frame_failures += 1
            # Centered mod-q residual for empirical std
            w_mod = np.mod(acc, p.q)
            w_c = np.where(w_mod > p.q // 2, w_mod - p.q, w_mod)
            sum_sq_w += float(np.sum(w_c.astype(np.float64) ** 2))

    p_hat = frame_failures / n_trials
    # Wilson score 95% confidence interval for binomial proportion
    z = 1.959963984540054
    denom = 1.0 + (z ** 2) / n_trials
    center = (p_hat + (z ** 2) / (2.0 * n_trials)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + (z ** 2) / (4.0 * n_trials)) / n_trials) / denom
    )
    ci95 = (max(0.0, center - half_width), min(1.0, center + half_width))

    return MonteCarloDFPResult(
        n_trials=n_trials,
        frame_failures=frame_failures,
        bit_failures=bit_failures,
        total_bits=total_bits,
        empirical_joint_dfp=p_hat,
        empirical_joint_dfp_ci95=ci95,
        empirical_marginal_ber=bit_failures / total_bits,
        empirical_residual_std=math.sqrt(sum_sq_w / total_bits),
        seed=seed,
    )
