"""Cryptographic security estimation via flattened-LWE lattice attack analysis.

Interface & Backend Transparency:
  1. Official Lattice Estimator Adapter:
     Checks whether SageMath (`sage`) and Albrecht et al.'s official
     `lattice-estimator` (`LWE.estimate(params)`) are installed in the runtime
     environment. When available and enabled, delegates directly to `LWE.estimate`.
  2. Mathematically Grounded Analytic BKZ / BDGL16 Fallback:
     When SageMath is unavailable, evaluates the standard flattened-LWE lattice
     attacks using the Geometric Series Assumption (GSA), Chen's (2013) BKZ
     root-Hermite factor delta_0(beta), and the BDGL16 classical sieving ROP
     cost model (Becker-Ducas-Gama-Laarhoven 2016; Albrecht et al. 2018):
       - Primal uSVP (Kannan embedding with secret/error balancing zeta = sigma_e/sigma_s)
       - Primal BDD (BKZ-beta reduction + final SVP-eta decoding)
       - Primal Hybrid (Albrecht-Goepfert-Virdia-Wunderer 2017, non-MITM coordinate guessing + BDD)
       - Dual Distinguishing Attack (Micciancio-Regev / Albrecht 2017 amortized sieving)

CRITICAL SECURITY DISCLAIMER:
  All estimates operate on a *flattened-LWE proxy* with secret dimension
  n_eff = k * N and sample bound derived from the public equations
  (m_pk = k * N for key recovery; m_ct = (k + 1) * N for ciphertext/message
  recovery). Flattening discards the ring/module negacyclic Toeplitz structure
  and therefore does NOT constitute a formal Module-LWE security proof or
  capture potential future algebraic module attacks. Estimated attack cost
  (log2 ROP) is kept strictly distinct from NIST security categories and
  formal security reductions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

from research.src.correctness.pke import ModuleLWEParams


@dataclass(frozen=True)
class AttackEstimate:
    """Single lattice attack cost estimate."""

    attack_name: str
    rop_log2: float
    core_svp_classical: float
    core_svp_quantum: float
    memory_log2: float
    bkz_beta: int
    lattice_dim_d: int
    samples_used_m: int
    extra_params: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return {
            "attack_name": self.attack_name,
            "rop_log2": self.rop_log2,
            "core_svp_classical": self.core_svp_classical,
            "core_svp_quantum": self.core_svp_quantum,
            "memory_log2": self.memory_log2,
            "bkz_beta": self.bkz_beta,
            "lattice_dim_d": self.lattice_dim_d,
            "samples_used_m": self.samples_used_m,
            "extra_params": dict(self.extra_params),
        }


@dataclass(frozen=True)
class SecurityEstimateResult:
    """Complete flattened-LWE security proxy estimate across attack models."""

    params: ModuleLWEParams
    supported: bool
    backend: str
    cost_model: str
    n_eff: int
    m_pk: int
    m_ct: int
    m_max_used: int
    lambda_proxy_rop_log2: float
    lambda_proxy_core_svp_c: float
    lambda_proxy_core_svp_q: float
    best_attack: str
    best_bkz_beta: int
    best_memory_log2: float
    attacks: Dict[str, AttackEstimate]
    limitations: List[str]
    unsupported_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "supported": self.supported,
            "backend": self.backend,
            "cost_model": self.cost_model,
            "n_eff": self.n_eff,
            "m_pk": self.m_pk,
            "m_ct": self.m_ct,
            "m_max_used": self.m_max_used,
            "lambda_proxy_rop_log2": self.lambda_proxy_rop_log2,
            "lambda_proxy_core_svp_c": self.lambda_proxy_core_svp_c,
            "lambda_proxy_core_svp_q": self.lambda_proxy_core_svp_q,
            "best_attack": self.best_attack,
            "best_bkz_beta": self.best_bkz_beta,
            "best_memory_log2": self.best_memory_log2,
            "attacks": {k: v.to_dict() for k, v in self.attacks.items()},
            "limitations": list(self.limitations),
            "unsupported_reason": self.unsupported_reason,
        }


@lru_cache(maxsize=1)
def official_lattice_estimator_available() -> bool:
    """Check whether SageMath + official `lattice-estimator` (`estimator.LWE`) is installed."""
    sage_bin = shutil.which("sage")
    if sage_bin is None:
        return False
    try:
        proc = subprocess.run(
            [sage_bin, "-python", "-c", "from estimator import LWE, ND; print('OK')"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0 and "OK" in proc.stdout
    except Exception:
        return False


def delta_0(beta: int) -> float:
    """BKZ-beta root-Hermite factor delta_0(beta) (Chen 2013 / Lattice Estimator).

    For beta >= 50 uses Chen's asymptotic formula:
        delta_0(beta) = ((beta / (2 pi e)) * (pi * beta)^(1/beta))^(1 / (2*(beta - 1))).
    For small beta < 50 uses empirical interpolation anchored at LLL (beta=2 -> 1.0219)
    and beta=50 (~1.01219), matching Albrecht et al.'s `reduction.delta()`.
    """
    if beta <= 2:
        return 1.02190
    if beta < 50:
        # Smooth empirical interpolation matching Lattice Estimator small-beta table
        # (beta=40 -> 1.0128, beta=50 -> 1.01219)
        d50 = delta_0(50)
        d2 = 1.02190
        t = (math.log(beta) - math.log(2.0)) / (math.log(50.0) - math.log(2.0))
        return d2 * ((d50 / d2) ** t)
    b = float(beta)
    val = (b / (2.0 * math.pi * math.e)) * ((math.pi * b) ** (1.0 / b))
    return val ** (1.0 / (2.0 * (b - 1.0)))


def svp_cost_bdgl16_log2(beta: int) -> float:
    """Classical BDGL16 SVP oracle cost in log2 ring/gate ops (Albrecht et al. RC.BDGL16)."""
    if beta <= 2:
        return 0.0
    return 0.292 * beta + 16.4


def bkz_cost_bdgl16_log2(d: int, beta: int, tours: int = 8) -> float:
    """BKZ-2.0 cost with `tours` tours calling BDGL16 SVP-beta oracle."""
    if beta <= 2:
        # LLL polynomial cost ~ O(d^3)
        return 3.0 * math.log2(max(2, d))
    svp_calls = max(1, tours * max(1, d - beta + 1))
    return svp_cost_bdgl16_log2(beta) + math.log2(svp_calls)


def sieve_memory_bdgl16_log2(beta: int, d: int) -> float:
    """Classical BDGL16 sieving memory complexity in log2 words."""
    if beta <= 2:
        return 2.0 * math.log2(max(2, d))
    return max(0.2075 * beta + 16.4, 2.0 * math.log2(max(2, d)))


def _log2_add(a: float, b: float) -> float:
    """Compute log2(2^a + 2^b) stably."""
    if a < b:
        a, b = b, a
    if b == -math.inf:
        return a
    diff = b - a
    if diff < -50.0:
        return a
    return a + math.log2(1.0 + (2.0 ** diff))


def _estimate_primal_usvp(
    n: int,
    q: int,
    sigma_s: float,
    sigma_e: float,
    m_max: int,
) -> AttackEstimate:
    """Primal uSVP via Kannan embedding with secret/error balancing zeta = sigma_e/sigma_s."""
    zeta = sigma_e / sigma_s
    log2_q = math.log2(q)
    log2_zeta = math.log2(zeta)
    log2_se = math.log2(sigma_e)

    def succeeds_for_beta(beta: int) -> Tuple[bool, int, int]:
        ld = math.log2(delta_0(beta))
        # Analytic optimum for d maximizing RHS(d) = (2*beta - d - 1)*ld + ((d - n - 1)*log2_q + n*log2_zeta + log2_se)/d
        num = (n + 1) * log2_q - n * log2_zeta - log2_se
        if num > 0 and ld > 0:
            d_star = int(round(math.sqrt(num / ld)))
        else:
            d_star = n + m_max + 1
        d_lo = max(beta + 1, n + 2)
        d_hi = n + m_max + 1
        if d_lo > d_hi:
            return False, 0, 0
        d_cand = max(d_lo, min(d_hi, d_star))

        lhs = 0.5 * math.log2(beta) + log2_se
        best_margin = -math.inf
        best_d = d_cand
        # Check local neighborhood around analytic optimum
        for d in (d_cand, max(d_lo, d_cand - 1), min(d_hi, d_cand + 1), d_lo, d_hi):
            m = d - n - 1
            log2_det = m * log2_q + n * log2_zeta + log2_se
            rhs = (2 * beta - d - 1) * ld + log2_det / d
            margin = rhs - lhs
            if margin > best_margin:
                best_margin = margin
                best_d = d
        return best_margin >= 0.0, best_d, best_d - n - 1

    # Binary search minimum feasible beta
    lo, hi = 2, min(n + m_max, 2500)
    while not succeeds_for_beta(hi)[0] and hi < n + m_max:
        hi = min(n + m_max, hi * 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if succeeds_for_beta(mid)[0]:
            hi = mid
        else:
            lo = mid + 1

    beta_star = lo
    ok, d_star, m_star = succeeds_for_beta(beta_star)
    if not ok:
        d_star = n + m_max + 1
        m_star = m_max

    rop = bkz_cost_bdgl16_log2(d_star, beta_star)
    mem = sieve_memory_bdgl16_log2(beta_star, d_star)
    return AttackEstimate(
        attack_name="primal_usvp",
        rop_log2=rop,
        core_svp_classical=0.292 * beta_star,
        core_svp_quantum=0.265 * beta_star,
        memory_log2=mem,
        bkz_beta=beta_star,
        lattice_dim_d=d_star,
        samples_used_m=m_star,
        extra_params={"zeta": zeta},
    )


def _estimate_primal_bdd(
    n: int,
    q: int,
    sigma_s: float,
    sigma_e: float,
    m_max: int,
    usvp_beta_hint: int,
) -> AttackEstimate:
    """Primal BDD (BKZ-beta reduction followed by final SVP-eta decoding)."""
    zeta = sigma_e / sigma_s
    log2_q = math.log2(q)
    log2_zeta = math.log2(zeta)
    log2_se = math.log2(sigma_e)

    best_rop = math.inf
    best_tuple: Optional[Tuple[int, int, int, int]] = None  # (beta, eta, d, m)

    # Optimal BDD beta is typically within [usvp_beta - 45, usvp_beta]
    beta_min = max(2, usvp_beta_hint - 55)
    beta_max = usvp_beta_hint

    # Coarse-to-fine search over beta
    betas = sorted(set(list(range(beta_min, beta_max + 1, 3)) + [beta_max]))
    for beta in betas:
        ld = math.log2(delta_0(beta))
        num = n * log2_q - n * log2_zeta
        d_star = int(round(math.sqrt(max(1.0, num) / max(ld, 1e-9))))
        d_lo = max(beta + 1, n + 1)
        d_hi = n + m_max
        d = max(d_lo, min(d_hi, d_star))
        m = d - n
        log2_det = m * log2_q + n * log2_zeta

        # Find minimal eta >= beta such that sqrt(eta) * sigma_e <= delta_0(beta)^(2*eta - d - 1) * det^(1/d)
        # Note: RHS increases with eta as 2*ld*eta while LHS increases as 0.5*log2(eta).
        lo_e, hi_e = beta, min(d, beta + 120)
        def bdd_ok(eta: int) -> bool:
            lhs = 0.5 * math.log2(eta) + log2_se
            rhs = (2 * eta - d - 1) * ld + log2_det / d
            return rhs >= lhs

        if not bdd_ok(hi_e):
            continue
        while lo_e < hi_e:
            mid = (lo_e + hi_e) // 2
            if bdd_ok(mid):
                hi_e = mid
            else:
                lo_e = mid + 1
        eta_star = lo_e
        rop = _log2_add(bkz_cost_bdgl16_log2(d, beta), svp_cost_bdgl16_log2(eta_star))
        if rop < best_rop:
            best_rop = rop
            best_tuple = (beta, eta_star, d, m)

    # Local refinement around best beta
    if best_tuple is not None:
        b0 = best_tuple[0]
        for beta in range(max(2, b0 - 3), min(beta_max, b0 + 3) + 1):
            ld = math.log2(delta_0(beta))
            num = n * log2_q - n * log2_zeta
            d_star = int(round(math.sqrt(max(1.0, num) / max(ld, 1e-9))))
            d = max(max(beta + 1, n + 1), min(n + m_max, d_star))
            m = d - n
            log2_det = m * log2_q + n * log2_zeta
            lo_e, hi_e = beta, min(d, beta + 120)
            def bdd_ok2(eta: int) -> bool:
                return (2 * eta - d - 1) * ld + log2_det / d >= 0.5 * math.log2(eta) + log2_se
            if not bdd_ok2(hi_e):
                continue
            while lo_e < hi_e:
                mid = (lo_e + hi_e) // 2
                if bdd_ok2(mid):
                    hi_e = mid
                else:
                    lo_e = mid + 1
            rop = _log2_add(bkz_cost_bdgl16_log2(d, beta), svp_cost_bdgl16_log2(lo_e))
            if rop < best_rop:
                best_rop = rop
                best_tuple = (beta, lo_e, d, m)

    if best_tuple is None:
        # Fallback to uSVP-like boundary
        beta_star = usvp_beta_hint
        eta_star = usvp_beta_hint
        d_star = n + m_max
        m_star = m_max
        best_rop = bkz_cost_bdgl16_log2(d_star, beta_star)
    else:
        beta_star, eta_star, d_star, m_star = best_tuple

    eff_beta = max(beta_star, eta_star)
    mem = sieve_memory_bdgl16_log2(eff_beta, d_star)
    return AttackEstimate(
        attack_name="primal_bdd",
        rop_log2=best_rop,
        core_svp_classical=0.292 * eff_beta,
        core_svp_quantum=0.265 * eff_beta,
        memory_log2=mem,
        bkz_beta=beta_star,
        lattice_dim_d=d_star,
        samples_used_m=m_star,
        extra_params={"eta_bdd": eta_star, "zeta": zeta},
    )


def _estimate_primal_hybrid(
    n: int,
    q: int,
    sigma_s: float,
    sigma_e: float,
    secret_entropy_bits: float,
    m_max: int,
    bdd_baseline: AttackEstimate,
) -> AttackEstimate:
    """Primal Hybrid attack (non-MITM guessing of h coordinates + reduced BDD).

    Follows Albrecht-Goepfert-Virdia-Wunderer (2017):
      - Guess h coordinates of s (expected enumeration cost ~ 2^(h * H(chi_s))).
      - Run BKZ-beta once on reduced (n - h + m)-dim lattice.
      - Decode each guess using final SVP-eta decoding.
      - Total ROP = BKZ(d', beta) + 2^(h * H(chi_s)) * SVP(eta).
    """
    best_rop = bdd_baseline.rop_log2
    best_attack = AttackEstimate(
        attack_name="primal_hybrid",
        rop_log2=bdd_baseline.rop_log2,
        core_svp_classical=bdd_baseline.core_svp_classical,
        core_svp_quantum=bdd_baseline.core_svp_quantum,
        memory_log2=bdd_baseline.memory_log2,
        bkz_beta=bdd_baseline.bkz_beta,
        lattice_dim_d=bdd_baseline.lattice_dim_d,
        samples_used_m=bdd_baseline.samples_used_m,
        extra_params={"guessed_coords_h": 0, "secret_entropy_bits": secret_entropy_bits},
    )

    if secret_entropy_bits <= 0.0:
        return best_attack

    # Upper bound on h: h * H(chi_s) cannot exceed baseline ROP
    h_max = min(n - 32, int(bdd_baseline.rop_log2 / max(secret_entropy_bits, 0.25)))
    if h_max < 8:
        return best_attack

    step = max(8, h_max // 12)
    h_candidates = list(range(step, h_max + 1, step))

    for h in h_candidates:
        n_red = n - h
        guess_cost_log2 = h * secret_entropy_bits
        if guess_cost_log2 >= best_rop:
            break
        usvp_red = _estimate_primal_usvp(n_red, q, sigma_s, sigma_e, m_max)
        # In hybrid attack, we want small eta (so 2^(h*H) * SVP(eta) stays below BKZ(beta))
        # Solve for beta such that BKZ(d', beta) ~ guess_cost + SVP(eta)
        # Test a small grid of eta in [2, min(usvp_red.bkz_beta, 160)]
        zeta = sigma_e / sigma_s
        log2_q = math.log2(q)
        log2_zeta = math.log2(zeta)
        log2_se = math.log2(sigma_e)

        for eta in (2, 40, 60, 80, 100, 140):
            if eta > usvp_red.bkz_beta:
                continue
            decode_total = guess_cost_log2 + svp_cost_bdgl16_log2(eta)
            if decode_total >= best_rop:
                continue
            # Find minimum beta >= eta such that reduced lattice satisfies BDD with final blocksize eta
            lo_b, hi_b = max(2, eta), usvp_red.bkz_beta
            def hybrid_ok(beta: int) -> Tuple[bool, int, int]:
                ld = math.log2(delta_0(beta))
                num = n_red * log2_q - n_red * log2_zeta
                d_star = int(round(math.sqrt(max(1.0, num) / max(ld, 1e-9))))
                d = max(max(beta + 1, n_red + 1), min(n_red + m_max, d_star))
                m = d - n_red
                log2_det = m * log2_q + n_red * log2_zeta
                rhs = (2 * eta - d - 1) * ld + log2_det / d
                lhs = 0.5 * math.log2(max(2, eta)) + log2_se
                return rhs >= lhs, d, m

            if not hybrid_ok(hi_b)[0]:
                continue
            while lo_b < hi_b:
                mid = (lo_b + hi_b) // 2
                if hybrid_ok(mid)[0]:
                    hi_b = mid
                else:
                    lo_b = mid + 1
            ok, d_red, m_red = hybrid_ok(lo_b)
            if not ok:
                continue
            bkz_c = bkz_cost_bdgl16_log2(d_red, lo_b)
            rop = _log2_add(bkz_c, decode_total)
            if rop < best_rop:
                best_rop = rop
                mem = sieve_memory_bdgl16_log2(max(lo_b, eta), d_red)
                # Effective classical Core-SVP equivalent
                core_c = max(0.292 * lo_b, guess_cost_log2 + 0.292 * eta)
                core_q = max(0.265 * lo_b, 0.5 * guess_cost_log2 + 0.265 * eta)
                best_attack = AttackEstimate(
                    attack_name="primal_hybrid",
                    rop_log2=rop,
                    core_svp_classical=core_c,
                    core_svp_quantum=core_q,
                    memory_log2=mem,
                    bkz_beta=lo_b,
                    lattice_dim_d=d_red,
                    samples_used_m=m_red,
                    extra_params={
                        "guessed_coords_h": h,
                        "eta_bdd": eta,
                        "secret_entropy_bits": secret_entropy_bits,
                    },
                )

    return best_attack


def _estimate_dual_attack(
    n: int,
    q: int,
    sigma_s: float,
    sigma_e: float,
    m_max: int,
    usvp_beta_hint: int,
) -> AttackEstimate:
    """Dual distinguishing attack (Micciancio-Regev / Albrecht 2017 amortized sieving).

    Dual lattice Lambda_q^perp(A^T) scaled by zeta^-1 = sigma_s / sigma_e on the n
    secret coordinates has dimension d = m + n and determinant (q * sigma_s / sigma_e)^n.
    Shortest dual vector norm: ell = delta_0(beta)^(d - 1) * det^(1/d).
    Distinguishing advantage: eps = 4 * exp(-2 * pi^2 * (ell * sigma_e / q)^2).
    Required samples R = max(1, eps^-2); amortized BDGL16 sieving yields 2^(0.2075*beta)
    short vectors per sieve call.
    """
    ln_q = math.log(q)
    ln_det = n * math.log(q * sigma_s / sigma_e)
    ln2 = math.log(2.0)

    def eval_beta(beta: int) -> Tuple[float, int, int, float]:
        ln_d0 = math.log(delta_0(beta))
        # Optimal d minimizing (d-1)*ln_d0 + ln_det/d is d* = sqrt(ln_det / ln_d0)
        d_star = int(round(math.sqrt(max(1.0, ln_det) / max(ln_d0, 1e-12))))
        d_lo = max(beta + 1, n + 1)
        d_hi = n + m_max
        d = max(d_lo, min(d_hi, d_star))
        m = d - n

        ln_ell = (d - 1) * ln_d0 + ln_det / d
        tau = math.exp(ln_ell) * sigma_e / q
        # log2(eps^-2) = (4 * pi^2 * tau^2 - 2 * ln(4)) / ln(2)
        req_samples_log2 = max(0.0, (4.0 * (math.pi ** 2) * (tau ** 2) - 4.0 * ln2) / ln2)
        # Amortized short vectors produced per BDGL16 sieve
        sieve_vectors_log2 = 0.2075 * beta if beta > 2 else 0.0
        repetitions_log2 = max(0.0, req_samples_log2 - sieve_vectors_log2)
        rop = bkz_cost_bdgl16_log2(d, beta) + repetitions_log2
        return rop, d, m, req_samples_log2

    # Search beta around usvp_beta_hint (dual beta is close to primal beta)
    lo_b = max(2, usvp_beta_hint - 90)
    hi_b = min(n + m_max, usvp_beta_hint + 90)

    best_rop = math.inf
    best_info: Tuple[int, int, int, float] = (usvp_beta_hint, n + m_max, m_max, 0.0)

    for beta in range(lo_b, hi_b + 1, 4):
        rop, d, m, req = eval_beta(beta)
        if rop < best_rop:
            best_rop = rop
            best_info = (beta, d, m, req)

    b0 = best_info[0]
    for beta in range(max(2, b0 - 4), min(n + m_max, b0 + 4) + 1):
        rop, d, m, req = eval_beta(beta)
        if rop < best_rop:
            best_rop = rop
            best_info = (beta, d, m, req)

    beta_star, d_star, m_star, req_log2 = best_info
    sieve_vec = 0.2075 * beta_star if beta_star > 2 else 0.0
    rep_log2 = max(0.0, req_log2 - sieve_vec)
    mem = sieve_memory_bdgl16_log2(beta_star, d_star)
    return AttackEstimate(
        attack_name="dual_distinguish",
        rop_log2=best_rop,
        core_svp_classical=0.292 * beta_star + rep_log2,
        core_svp_quantum=0.265 * beta_star + 0.5 * rep_log2,
        memory_log2=mem,
        bkz_beta=beta_star,
        lattice_dim_d=d_star,
        samples_used_m=m_star,
        extra_params={"req_samples_log2": req_log2, "repetitions_log2": rep_log2},
    )


def _estimate_via_official_sage(params: ModuleLWEParams, m_max: int) -> Optional[SecurityEstimateResult]:
    """Invoke official Albrecht et al. Lattice Estimator via `sage -python` if available."""
    sage_bin = shutil.which("sage")
    if sage_bin is None:
        return None
    dist_s = params.dist_s()
    dist_e = params.dist_e()

    def nd_expr(spec_family: str, param_val: float, std_val: float) -> Optional[str]:
        if spec_family == "cbd":
            return f"ND.CenteredBinomial({int(round(param_val))})"
        if spec_family == "discrete_gaussian":
            return f"ND.DiscreteGaussian({std_val!r})"
        return None

    xs_expr = nd_expr(params.chi_s.family, params.chi_s.param, dist_s.std())
    xe_expr = nd_expr(params.chi_e.family, params.chi_e.param, dist_e.std())
    if xs_expr is None or xe_expr is None:
        return None

    script = (
        "import json, math\n"
        "from estimator import LWE, ND\n"
        f"p = LWE.Parameters(n={params.n_eff}, q={params.q}, Xs={xs_expr}, Xe={xe_expr}, m={m_max})\n"
        "res = LWE.estimate(p, quiet=True)\n"
        "out = {}\n"
        "for k, v in res.items():\n"
        "    out[k] = {\n"
        "        'rop_log2': float(math.log2(float(v['rop']))) if float(v['rop']) > 0 else float('inf'),\n"
        "        'beta': int(v.get('beta', 0)),\n"
        "        'd': int(v.get('d', 0)),\n"
        "        'mem_log2': float(math.log2(float(v.get('mem', 1)))) if float(v.get('mem', 1)) > 0 else 0.0,\n"
        "    }\n"
        "print(json.dumps(out))\n"
    )
    try:
        proc = subprocess.run(
            [sage_bin, "-python", "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            return None
        raw = json.loads(proc.stdout.strip().splitlines()[-1])
        attacks: Dict[str, AttackEstimate] = {}
        for name, info in raw.items():
            beta = int(info["beta"])
            attacks[name] = AttackEstimate(
                attack_name=name,
                rop_log2=float(info["rop_log2"]),
                core_svp_classical=0.292 * beta,
                core_svp_quantum=0.265 * beta,
                memory_log2=float(info["mem_log2"]),
                bkz_beta=beta,
                lattice_dim_d=int(info["d"]),
                samples_used_m=max(0, int(info["d"]) - params.n_eff),
                extra_params={"source": "official_lattice_estimator"},
            )
        best = min(attacks.values(), key=lambda a: a.rop_log2)
        return SecurityEstimateResult(
            params=params,
            supported=True,
            backend="official_lattice_estimator_sage",
            cost_model="LWE.estimate_default",
            n_eff=params.n_eff,
            m_pk=params.k * params.N,
            m_ct=(params.k + 1) * params.N,
            m_max_used=m_max,
            lambda_proxy_rop_log2=best.rop_log2,
            lambda_proxy_core_svp_c=best.core_svp_classical,
            lambda_proxy_core_svp_q=best.core_svp_quantum,
            best_attack=best.attack_name,
            best_bkz_beta=best.bkz_beta,
            best_memory_log2=best.memory_log2,
            attacks=attacks,
            limitations=[
                "Flattened-LWE proxy (n_eff = k*N); discards negacyclic module block structure.",
                "Estimated attack cost is not a formal Module-LWE security proof.",
            ],
        )
    except Exception:
        return None


def estimate_security(
    params: ModuleLWEParams,
    sample_mode: str = "conservative_ct",
    prefer_official_estimator: bool = True,
) -> SecurityEstimateResult:
    """Estimate flattened-LWE security proxy lambda_proxy = min_a log2(ROP_a).

    Args:
        params: Experimental Module-LWE parameter configuration.
        sample_mode:
          - "pk_only": m_max = k * N (from b = A s + e).
          - "conservative_ct": m_max = (k + 1) * N (accounts for ciphertext u, v).
        prefer_official_estimator: Try official Sage Lattice Estimator first if installed.
    """
    n_eff = params.n_eff
    m_pk = params.k * params.N
    m_ct = (params.k + 1) * params.N
    m_max = m_pk if sample_mode == "pk_only" else m_ct

    supported_families = {"cbd", "discrete_gaussian"}
    if params.chi_s.family not in supported_families or params.chi_e.family not in supported_families:
        return SecurityEstimateResult(
            params=params,
            supported=False,
            backend="unsupported",
            cost_model="BDGL16",
            n_eff=n_eff,
            m_pk=m_pk,
            m_ct=m_ct,
            m_max_used=m_max,
            lambda_proxy_rop_log2=float("nan"),
            lambda_proxy_core_svp_c=float("nan"),
            lambda_proxy_core_svp_q=float("nan"),
            best_attack="unsupported",
            best_bkz_beta=0,
            best_memory_log2=float("nan"),
            attacks={},
            limitations=[],
            unsupported_reason=f"Unsupported distribution family ({params.chi_s.family}, {params.chi_e.family})",
        )

    if prefer_official_estimator and official_lattice_estimator_available():
        official = _estimate_via_official_sage(params, m_max)
        if official is not None:
            return official

    dist_s = params.dist_s()
    dist_e = params.dist_e()
    sigma_s = dist_s.std()
    sigma_e = dist_e.std()
    h_s = dist_s.shannon_entropy_bits()

    if sigma_s <= 0.0 or sigma_e <= 0.0:
        return SecurityEstimateResult(
            params=params,
            supported=False,
            backend="analytic_bkz_bdgl16_fallback",
            cost_model="BDGL16",
            n_eff=n_eff,
            m_pk=m_pk,
            m_ct=m_ct,
            m_max_used=m_max,
            lambda_proxy_rop_log2=float("nan"),
            lambda_proxy_core_svp_c=float("nan"),
            lambda_proxy_core_svp_q=float("nan"),
            best_attack="unsupported",
            best_bkz_beta=0,
            best_memory_log2=float("nan"),
            attacks={},
            limitations=[],
            unsupported_reason="Degenerate zero-variance secret or error distribution",
        )

    usvp = _estimate_primal_usvp(n_eff, params.q, sigma_s, sigma_e, m_max)
    bdd = _estimate_primal_bdd(n_eff, params.q, sigma_s, sigma_e, m_max, usvp.bkz_beta)
    hybrid = _estimate_primal_hybrid(n_eff, params.q, sigma_s, sigma_e, h_s, m_max, bdd)
    dual = _estimate_dual_attack(n_eff, params.q, sigma_s, sigma_e, m_max, usvp.bkz_beta)

    attacks = {
        "primal_usvp": usvp,
        "primal_bdd": bdd,
        "primal_hybrid": hybrid,
        "dual_distinguish": dual,
    }
    best = min(attacks.values(), key=lambda a: a.rop_log2)
    best_core_c = min(a.core_svp_classical for a in attacks.values())
    best_core_q = min(a.core_svp_quantum for a in attacks.values())

    limitations = [
        "Flattened-LWE proxy (n_eff = k*N); negacyclic ring/module block correlations are not modeled.",
        "SageMath official lattice-estimator unavailable on host; uses analytic GSA + BKZ-2.0 + BDGL16 ROP estimator.",
        "Does not model MATZOV (2022) dual-FFT improvements, algebraic attacks, or side-channel leakage.",
        "Estimated attack cost (log2 ROP) is distinct from NIST security categories and formal security proofs.",
    ]

    return SecurityEstimateResult(
        params=params,
        supported=True,
        backend="analytic_bkz_bdgl16_fallback",
        cost_model="BDGL16 (0.292*beta + 16.4 + log2(8*(d-beta+1)))",
        n_eff=n_eff,
        m_pk=m_pk,
        m_ct=m_ct,
        m_max_used=m_max,
        lambda_proxy_rop_log2=best.rop_log2,
        lambda_proxy_core_svp_c=best_core_c,
        lambda_proxy_core_svp_q=best_core_q,
        best_attack=best.attack_name,
        best_bkz_beta=best.bkz_beta,
        best_memory_log2=best.memory_log2,
        attacks=attacks,
        limitations=limitations,
    )
