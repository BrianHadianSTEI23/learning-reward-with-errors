"""Cryptographic security proxy estimation and ML-KEM reference validation."""

from research.src.security.estimator import (
    AttackEstimate,
    SecurityEstimateResult,
    estimate_security,
    official_lattice_estimator_available,
)
from research.src.security.reference import (
    ML_KEM_PROFILES,
    validate_ml_kem_references,
)

__all__ = [
    "AttackEstimate",
    "SecurityEstimateResult",
    "estimate_security",
    "official_lattice_estimator_available",
    "ML_KEM_PROFILES",
    "validate_ml_kem_references",
]
