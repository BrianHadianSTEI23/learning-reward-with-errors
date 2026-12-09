"""ML-KEM (FIPS 203) reference parameter validation and benchmark comparison.

ML-KEM-768 is the principal reference profile:
  N = 256, k = 3, q = 3329, eta1 = 2, eta2 = 2, du = 10, dv = 4.
  Standardized FIPS 203 sizes: ek (pk) = 1184 bytes, ct = 1088 bytes (total 2272 bytes).
  Published Kyber-768 / ML-KEM-768 reference figures:
    - Core-SVP classical (Kyber Round 3 spec, Table 4): ~182-183 bits (primal beta ~625-628)
    - Standardized compressed DFR (including du=10, dv=4 rounding noise): ~2^-164.8.

This module explicitly distinguishes:
  1. Standardized FIPS 203 ML-KEM (compressed ciphertext + Fujisaki-Okamoto KEM).
  2. Our experimental uncompressed Module-LWE PKE evaluated at ML-KEM's (N, k, q, eta1, eta2),
     which omits (du, dv) compression noise and therefore yields larger serialized
     ciphertexts and much smaller uncompressed DFP upper bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from research.src.correctness.dfp import evaluate_dfp_exact_convolution
from research.src.correctness.pke import ModuleLWEParams, compute_communication_sizes
from research.src.distributions.discrete import DistributionSpec
from research.src.security.estimator import estimate_security


@dataclass(frozen=True)
class MLKEMReferenceProfile:
    """FIPS 203 ML-KEM standardized reference specification."""

    name: str
    nist_category: int
    N: int
    k: int
    q: int
    eta1: int
    eta2: int
    du: int
    dv: int
    fips203_pk_bytes: int
    fips203_ct_bytes: int
    published_core_svp_c_approx: float
    published_compressed_log2_dfr_approx: float


ML_KEM_PROFILES: Dict[str, MLKEMReferenceProfile] = {
    "ML-KEM-512": MLKEMReferenceProfile(
        name="ML-KEM-512",
        nist_category=1,
        N=256,
        k=2,
        q=3329,
        eta1=3,
        eta2=2,
        du=10,
        dv=4,
        fips203_pk_bytes=800,
        fips203_ct_bytes=768,
        published_core_svp_c_approx=118.0,
        published_compressed_log2_dfr_approx=-139.0,
    ),
    "ML-KEM-768": MLKEMReferenceProfile(
        name="ML-KEM-768",
        nist_category=3,
        N=256,
        k=3,
        q=3329,
        eta1=2,
        eta2=2,
        du=10,
        dv=4,
        fips203_pk_bytes=1184,
        fips203_ct_bytes=1088,
        published_core_svp_c_approx=182.0,
        published_compressed_log2_dfr_approx=-164.8,
    ),
    "ML-KEM-1024": MLKEMReferenceProfile(
        name="ML-KEM-1024",
        nist_category=5,
        N=256,
        k=4,
        q=3329,
        eta1=2,
        eta2=2,
        du=11,
        dv=5,
        fips203_pk_bytes=1568,
        fips203_ct_bytes=1568,
        published_core_svp_c_approx=256.0,
        published_compressed_log2_dfr_approx=-174.0,
    ),
}


def fips203_compressed_sizes(profile: MLKEMReferenceProfile) -> Dict[str, int]:
    """Verify FIPS 203 serialized encapsulation key and ciphertext byte formulas."""
    # FIPS 203: ek_bytes = 384 * k + 32 (12-bit packed NTT coeffs + 32-byte rho)
    # ct_bytes = 32 * (du * k + dv)
    pk_bytes = (profile.k * profile.N * 12) // 8 + 32
    ct_bytes = (profile.k * profile.N * profile.du + profile.N * profile.dv) // 8
    return {
        "formula_pk_bytes": pk_bytes,
        "formula_ct_bytes": ct_bytes,
        "formula_total_bytes": pk_bytes + ct_bytes,
        "matches_fips203_pk": pk_bytes == profile.fips203_pk_bytes,
        "matches_fips203_ct": ct_bytes == profile.fips203_ct_bytes,
    }


def validate_ml_kem_references() -> Dict[str, Dict[str, object]]:
    """Evaluate all three ML-KEM reference profiles and document exact scope distinctions."""
    report: Dict[str, Dict[str, object]] = {}
    for name, prof in ML_KEM_PROFILES.items():
        # Note: For ML-KEM-768 and ML-KEM-1024, eta1 == eta2 == 2 so our convention
        # (s, r ~ chi_s; e, e1, e2 ~ chi_e) matches the noise distributions identically.
        # For ML-KEM-512, FIPS 203 uses eta1=3 for (s, e, r) and eta2=2 for (e1, e2);
        # we evaluate (chi_s=CBD(3), chi_e=CBD(3)) for keygen-LWE consistency and note this explicitly.
        chi_s = DistributionSpec("cbd", float(prof.eta1))
        chi_e = DistributionSpec("cbd", float(prof.eta1))
        exp_params = ModuleLWEParams(N=prof.N, k=prof.k, q=prof.q, chi_s=chi_s, chi_e=chi_e)

        fips_check = fips203_compressed_sizes(prof)
        uncomp_sizes = compute_communication_sizes(exp_params)
        dfp_res = evaluate_dfp_exact_convolution(exp_params)
        sec_res = estimate_security(exp_params, sample_mode="conservative_ct")

        scope_note = (
            "Uncompressed PKE omits (du, dv) ciphertext compression noise and FO transform; "
            "its DFP upper bound is strictly smaller than FIPS 203 compressed DFR, and its "
            "uncompressed ciphertext is larger than FIPS 203."
        )
        if prof.eta1 != prof.eta2:
            scope_note += (
                f" Additionally, FIPS 203 {name} uses eta1={prof.eta1} for (s,e,r) and "
                f"eta2={prof.eta2} for (e1,e2), whereas the experimental model sets chi_s=chi_e=CBD({prof.eta1})."
            )

        report[name] = {
            "nist_category": prof.nist_category,
            "standardized_params": {
                "N": prof.N,
                "k": prof.k,
                "q": prof.q,
                "eta1": prof.eta1,
                "eta2": prof.eta2,
                "du": prof.du,
                "dv": prof.dv,
            },
            "fips203_size_validation": fips_check,
            "uncompressed_experimental_sizes": uncomp_sizes,
            "published_core_svp_c_approx": prof.published_core_svp_c_approx,
            "estimated_core_svp_c": sec_res.lambda_proxy_core_svp_c,
            "estimated_bdgl16_rop_log2": sec_res.lambda_proxy_rop_log2,
            "best_attack": sec_res.best_attack,
            "best_bkz_beta": sec_res.best_bkz_beta,
            "best_memory_log2": sec_res.best_memory_log2,
            "published_compressed_log2_dfr_approx": prof.published_compressed_log2_dfr_approx,
            "uncompressed_union_bound_log2_dfp": dfp_res.union_bound_log2_dfp,
            "uncompressed_noise_std": dfp_res.noise_std_exact,
            "scope_note": scope_note,
        }
    return report
