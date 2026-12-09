"""Uncompressed Module-LWE PKE construction over R_q = Z_q[X]/(X^N + 1).

Mathematical convention (consistent across KeyGen, Enc, Dec, DFP, and Size):
  - Ring: R_q = Z_q[X] / (X^N + 1), with N a power of two and q an odd integer >= 3.
  - Public matrix: A in R_q^{k x k}, uniformly random (expanded from 32-byte seed rho).
  - Secret vector: s in R_q^{k x 1}, coefficients i.i.d. from chi_s.
  - KeyGen error:  e in R_q^{k x 1}, coefficients i.i.d. from chi_e.
  - Public key:    pk = (rho, b), where b = A s + e (mod q) in R_q^{k x 1}.
  - Encryption of m in {0, 1}^N:
      r   <- chi_s^{k x 1}
      e_1 <- chi_e^{k x 1}
      e_2 <- chi_e
      u = A^T r + e_1 (mod q)                 in R_q^{k x 1}
      v = b^T r + e_2 + Encode(m) (mod q)     in R_q
      where Encode(m)_j = Delta * m_j, Delta = (q + 1) // 2.
  - Decryption:
      y = v - s^T u (mod q) = Encode(m) + w (mod q),
      with decryption residual w = e^T r + e_2 - s^T e_1 in R_q.
      Decode(y)_j = 1 iff floor(q/4) + 1 <= (y_j mod q) <= floor(3q/4), else 0.

No ciphertext compression or Fujisaki-Okamoto transform is applied in this
experimental uncompressed PKE model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np

from research.src.distributions.discrete import (
    DiscreteDistribution,
    DistributionSpec,
    make_distribution,
)


@dataclass(frozen=True)
class ModuleLWEParams:
    """Experimental parameter vector x = (N, k, q, chi_s, chi_e)."""

    N: int
    k: int
    q: int
    chi_s: DistributionSpec
    chi_e: DistributionSpec

    def __post_init__(self) -> None:
        if self.N < 2 or (self.N & (self.N - 1)) != 0:
            raise ValueError(f"N must be a power of two >= 2, got {self.N}")
        if self.k < 1:
            raise ValueError(f"Module rank k must be >= 1, got {self.k}")
        if self.q < 5 or self.q % 2 == 0:
            raise ValueError(f"Modulus q must be an odd integer >= 5, got {self.q}")

    @property
    def n_eff(self) -> int:
        """Flattened LWE secret dimension n_eff = k * N."""
        return self.k * self.N

    def dist_s(self) -> DiscreteDistribution:
        return make_distribution(self.chi_s)

    def dist_e(self) -> DiscreteDistribution:
        return make_distribution(self.chi_e)

    def key(self) -> Tuple[int, int, int, str, float, str, float]:
        return (
            self.N,
            self.k,
            self.q,
            self.chi_s.family,
            float(self.chi_s.param),
            self.chi_e.family,
            float(self.chi_e.param),
        )

    def label(self) -> str:
        return f"N={self.N},k={self.k},q={self.q},s={self.chi_s.label()},e={self.chi_e.label()}"

    def to_dict(self) -> Dict[str, object]:
        return {
            "N": self.N,
            "k": self.k,
            "q": self.q,
            "n_eff": self.n_eff,
            "chi_s": self.chi_s.to_dict(),
            "chi_e": self.chi_e.to_dict(),
        }


def encoding_scale(q: int) -> int:
    """Binary message encoding scaling factor Delta = ceil(q / 2) = (q + 1) // 2."""
    return (q + 1) // 2


def decoding_threshold(q: int) -> Dict[str, int]:
    """Derive exact integer decoding thresholds for binary encoding in Z_q.

    Under Encode(m) = Delta * m with Delta = (q + 1) // 2 and Decode(y) = 1 iff
    floor(q/4) + 1 <= (y mod q) <= floor(3q/4):
      - For m_j = 0: succeeds iff w_j in [-floor(q/4), +floor(q/4)] (mod q).
      - For m_j = 1: succeeds iff w_j in [floor(q/4)+1-Delta, floor(3q/4)-Delta] (mod q).
      - Worst-case symmetric threshold tau_wc: guaranteed correct decoding for both
        m_j in {0, 1} whenever |w_j|_q < tau_wc.
    """
    delta = encoding_scale(q)
    lo_dec1 = q // 4 + 1
    hi_dec1 = (3 * q) // 4

    # Allowed centered residual interval [lo, hi] for m=0 and m=1
    m0_lo = -(q // 4)
    m0_hi = q // 4
    m1_lo = lo_dec1 - delta
    m1_hi = hi_dec1 - delta

    # Worst-case symmetric threshold: |w_j|_q < tau_wc implies w_j is inside both intervals
    max_safe_abs = min(abs(m0_lo), abs(m0_hi), abs(m1_lo), abs(m1_hi))
    tau_wc = max_safe_abs + 1

    return {
        "q": q,
        "delta": delta,
        "decode1_lo": lo_dec1,
        "decode1_hi": hi_dec1,
        "m0_safe_lo": m0_lo,
        "m0_safe_hi": m0_hi,
        "m1_safe_lo": m1_lo,
        "m1_safe_hi": m1_hi,
        "tau_worst_case": tau_wc,
        "tau_m0": m0_hi + 1,
    }


def compute_communication_sizes(params: ModuleLWEParams) -> Dict[str, int]:
    """Compute exact serialized sizes for the uncompressed Module-LWE PKE.

    Each polynomial coefficient in Z_q = {0, ..., q - 1} is bit-packed using
    b_q = ceil(log2(q)) bits:
      - Public key pk = (rho, b): 32-byte seed + ceil(k * N * b_q / 8) bytes.
      - Ciphertext ct = (u, v):   ceil((k + 1) * N * b_q / 8) bytes.
      - Total communication size: pk_bytes + ct_bytes.

    Note: In the uncompressed construction, changing chi_s or chi_e alone does
    not alter bit-packed coefficient width b_q; size reductions occur only when
    distribution choices permit smaller (N, k, q) while satisfying constraints.
    """
    bits_per_coeff = int(math.ceil(math.log2(params.q)))
    seed_bytes = 32
    pk_poly_bytes = (params.k * params.N * bits_per_coeff + 7) // 8
    pk_bytes = seed_bytes + pk_poly_bytes
    ct_u_bytes = (params.k * params.N * bits_per_coeff + 7) // 8
    ct_v_bytes = (params.N * bits_per_coeff + 7) // 8
    ct_bytes = ((params.k + 1) * params.N * bits_per_coeff + 7) // 8
    return {
        "bits_per_coeff": bits_per_coeff,
        "seed_bytes": seed_bytes,
        "pk_bytes": pk_bytes,
        "ct_u_bytes": ct_u_bytes,
        "ct_v_bytes": ct_v_bytes,
        "ct_bytes": ct_bytes,
        "total_comm_bytes": pk_bytes + ct_bytes,
    }


def poly_mul_negacyclic(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """Exact multiplication in R_q = Z_q[X]/(X^N + 1) via integer convolution."""
    n = a.shape[-1]
    full = np.convolve(a.astype(np.int64), b.astype(np.int64))
    res = full[:n].copy()
    if len(full) > n:
        res[: len(full) - n] -= full[n:]
    return np.mod(res, q)


def matvec_mul_rq(A: np.ndarray, vec: np.ndarray, q: int) -> np.ndarray:
    """Multiply matrix A in R_q^{k x k} by vector vec in R_q^{k}."""
    k, _, n = A.shape
    out = np.zeros((k, n), dtype=np.int64)
    for i in range(k):
        acc = np.zeros(n, dtype=np.int64)
        for j in range(k):
            acc += poly_mul_negacyclic(A[i, j], vec[j], q)
        out[i] = np.mod(acc, q)
    return out


def inner_prod_rq(u: np.ndarray, v: np.ndarray, q: int) -> np.ndarray:
    """Inner product u^T v in R_q for vectors u, v in R_q^k."""
    k, n = u.shape
    acc = np.zeros(n, dtype=np.int64)
    for i in range(k):
        acc += poly_mul_negacyclic(u[i], v[i], q)
    return np.mod(acc, q)


def centered_mod(x: np.ndarray, q: int) -> np.ndarray:
    """Map residues into centered representatives in [-(q-1)//2, (q-1)//2]."""
    r = np.mod(x, q)
    half = q // 2
    return np.where(r > half, r - q, r)


class UncompressedModuleLWEPKE:
    """Reference software implementation of the experimental uncompressed PKE."""

    def __init__(self, params: ModuleLWEParams) -> None:
        self.params = params
        self.dist_s = params.dist_s()
        self.dist_e = params.dist_e()
        self.thresh = decoding_threshold(params.q)

    def keygen(self, rng: np.random.Generator) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
        p = self.params
        A = rng.integers(0, p.q, size=(p.k, p.k, p.N), dtype=np.int64)
        s = self.dist_s.sample((p.k, p.N), rng)
        e = self.dist_e.sample((p.k, p.N), rng)
        b = np.mod(matvec_mul_rq(A, s, p.q) + e, p.q)
        return (A, b), s

    def encode(self, message_bits: np.ndarray) -> np.ndarray:
        delta = self.thresh["delta"]
        return np.mod(message_bits.astype(np.int64) * delta, self.params.q)

    def decode(self, poly_y: np.ndarray) -> np.ndarray:
        y = np.mod(poly_y, self.params.q)
        is_one = (y >= self.thresh["decode1_lo"]) & (y <= self.thresh["decode1_hi"])
        return is_one.astype(np.int64)

    def encrypt(
        self,
        pk: Tuple[np.ndarray, np.ndarray],
        message_bits: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        p = self.params
        A, b = pk
        r = self.dist_s.sample((p.k, p.N), rng)
        e1 = self.dist_e.sample((p.k, p.N), rng)
        e2 = self.dist_e.sample((p.N,), rng)

        A_T = np.transpose(A, (1, 0, 2))
        u = np.mod(matvec_mul_rq(A_T, r, p.q) + e1, p.q)
        v = np.mod(inner_prod_rq(b, r, p.q) + e2 + self.encode(message_bits), p.q)
        return u, v

    def decrypt(self, sk: np.ndarray, ct: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        u, v = ct
        y = np.mod(v - inner_prod_rq(sk, u, self.params.q), self.params.q)
        return self.decode(y)

    def sample_decryption_trial(
        self,
        rng: np.random.Generator,
        message_bits: np.ndarray | None = None,
    ) -> Dict[str, object]:
        """Run one complete KeyGen-Enc-Dec cycle and return residual and error flags."""
        p = self.params
        if message_bits is None:
            message_bits = rng.integers(0, 2, size=p.N, dtype=np.int64)
        pk, sk = self.keygen(rng)
        ct = self.encrypt(pk, message_bits, rng)
        u, v = ct
        y = np.mod(v - inner_prod_rq(sk, u, p.q), p.q)
        w = centered_mod(y - self.encode(message_bits), p.q)
        m_hat = self.decode(y)
        bit_errors = int(np.sum(m_hat != message_bits))
        return {
            "residual": w,
            "max_abs_residual": int(np.max(np.abs(w))),
            "bit_errors": bit_errors,
            "frame_failed": bit_errors > 0,
        }
