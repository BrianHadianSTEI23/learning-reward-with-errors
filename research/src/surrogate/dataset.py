"""Experimental Module-LWE design space, feature encoding, and exact evaluator dataset builder."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from research.src.correctness.dfp import evaluate_dfp_exact_convolution
from research.src.correctness.pke import (
    ModuleLWEParams,
    compute_communication_sizes,
)
from research.src.distributions.discrete import DistributionSpec, make_distribution
from research.src.security.estimator import estimate_security

# Numerical clamping floor for regression of log2(DFP_UB); values <= -500 correspond
# to DFP <= 2^-500 (including deterministic zero-failure configurations).
LOG2_DFP_FLOOR = -500.0

FEATURE_NAMES: List[str] = [
    "log2_N",
    "k",
    "log2_n_eff",
    "log2_q",
    "bits_per_coeff",
    "is_cbd_s",
    "is_dg_s",
    "sigma_s",
    "log_sigma_s",
    "entropy_s",
    "support_s",
    "is_cbd_e",
    "is_dg_e",
    "sigma_e",
    "log_sigma_e",
    "entropy_e",
    "support_e",
    "log_sigma_ratio_e_over_s",
    "analytic_z_score",
    "log_analytic_z_score",
]


@dataclass(frozen=True)
class EvaluatedConfig:
    """Exact-evaluator record for a single experimental Module-LWE configuration."""

    params: ModuleLWEParams
    lambda_proxy_rop_log2: float
    lambda_proxy_core_svp_c: float
    best_attack: str
    best_bkz_beta: int
    best_memory_log2: float
    union_bound_log2_dfp_raw: float
    union_bound_log2_dfp_clamped: float
    deterministic_zero_failure: bool
    dfp_method: str
    noise_std_exact: float
    pk_bytes: int
    ct_bytes: int
    total_comm_bytes: int
    feasible: bool

    def to_flat_dict(self) -> Dict[str, object]:
        return {
            "N": self.params.N,
            "k": self.params.k,
            "q": self.params.q,
            "n_eff": self.params.n_eff,
            "chi_s_family": self.params.chi_s.family,
            "chi_s_param": self.params.chi_s.param,
            "chi_s_label": self.params.chi_s.label(),
            "chi_e_family": self.params.chi_e.family,
            "chi_e_param": self.params.chi_e.param,
            "chi_e_label": self.params.chi_e.label(),
            "lambda_proxy_rop_log2": self.lambda_proxy_rop_log2,
            "lambda_proxy_core_svp_c": self.lambda_proxy_core_svp_c,
            "best_attack": self.best_attack,
            "best_bkz_beta": self.best_bkz_beta,
            "best_memory_log2": self.best_memory_log2,
            "union_bound_log2_dfp_raw": self.union_bound_log2_dfp_raw,
            "union_bound_log2_dfp_clamped": self.union_bound_log2_dfp_clamped,
            "deterministic_zero_failure": self.deterministic_zero_failure,
            "dfp_method": self.dfp_method,
            "noise_std_exact": self.noise_std_exact,
            "pk_bytes": self.pk_bytes,
            "ct_bytes": self.ct_bytes,
            "total_comm_bytes": self.total_comm_bytes,
            "feasible": self.feasible,
        }


class DesignSpace:
    """Discrete combinatorial parameter space X = N x k x q x Chi_s x Chi_e."""

    def __init__(
        self,
        N_values: Sequence[int],
        k_values: Sequence[int],
        q_values: Sequence[int],
        cbd_eta_values: Sequence[int],
        gaussian_sigma_values: Sequence[float],
        tail_sigma_mult: float = 12.0,
    ) -> None:
        self.N_values = sorted(int(v) for v in N_values)
        self.k_values = sorted(int(v) for v in k_values)
        self.q_values = sorted(int(v) for v in q_values)
        self.tail_sigma_mult = float(tail_sigma_mult)

        # Build ordered distribution catalog sorted by actual discrete standard deviation
        specs: List[DistributionSpec] = []
        for eta in cbd_eta_values:
            specs.append(DistributionSpec("cbd", float(int(eta))))
        for sigma in gaussian_sigma_values:
            specs.append(DistributionSpec("discrete_gaussian", float(sigma), tail_sigma_mult))

        # Sort by discrete std so adjacent indices correspond to smooth variance transitions
        self.dist_specs: List[DistributionSpec] = sorted(
            specs, key=lambda sp: (make_distribution(sp).std(), sp.family)
        )
        self._dist_cache = {sp: make_distribution(sp) for sp in self.dist_specs}
        self._dist_index = {sp: i for i, sp in enumerate(self.dist_specs)}

    @property
    def total_cardinality(self) -> int:
        return (
            len(self.N_values)
            * len(self.k_values)
            * len(self.q_values)
            * len(self.dist_specs)
            * len(self.dist_specs)
        )

    def from_indices(self, idx_tuple: Tuple[int, int, int, int, int]) -> ModuleLWEParams:
        iN, ik, iq, is_, ie = idx_tuple
        return ModuleLWEParams(
            N=self.N_values[iN],
            k=self.k_values[ik],
            q=self.q_values[iq],
            chi_s=self.dist_specs[is_],
            chi_e=self.dist_specs[ie],
        )

    def to_indices(self, params: ModuleLWEParams) -> Tuple[int, int, int, int, int]:
        return (
            self.N_values.index(params.N),
            self.k_values.index(params.k),
            self.q_values.index(params.q),
            self._dist_index[params.chi_s],
            self._dist_index[params.chi_e],
        )

    def sample_unique_params(self, count: int, seed: int) -> List[ModuleLWEParams]:
        """Stratified unique random sampling covering all (N, k, q) strata cleanly."""
        rng = np.random.default_rng(seed)
        chosen: Dict[Tuple[int, int, int, int, int], ModuleLWEParams] = {}

        # First pass: stratified over (N, k, q) combinations
        n_strata = len(self.N_values) * len(self.k_values) * len(self.q_values)
        per_stratum = max(1, count // n_strata)
        for iN in range(len(self.N_values)):
            for ik in range(len(self.k_values)):
                for iq in range(len(self.q_values)):
                    for _ in range(per_stratum):
                        if len(chosen) >= count:
                            break
                        is_ = int(rng.integers(0, len(self.dist_specs)))
                        ie = int(rng.integers(0, len(self.dist_specs)))
                        tup = (iN, ik, iq, is_, ie)
                        if tup not in chosen:
                            chosen[tup] = self.from_indices(tup)

        # Fill remaining uniformly without replacement
        while len(chosen) < min(count, self.total_cardinality):
            tup = (
                int(rng.integers(0, len(self.N_values))),
                int(rng.integers(0, len(self.k_values))),
                int(rng.integers(0, len(self.q_values))),
                int(rng.integers(0, len(self.dist_specs))),
                int(rng.integers(0, len(self.dist_specs))),
            )
            if tup not in chosen:
                chosen[tup] = self.from_indices(tup)

        items = list(chosen.values())
        rng.shuffle(items)
        return items

    def encode_features(self, params: ModuleLWEParams) -> np.ndarray:
        """Encode ModuleLWEParams into a 20-dimensional numeric feature vector."""
        ds = self._dist_cache.get(params.chi_s) or params.dist_s()
        de = self._dist_cache.get(params.chi_e) or params.dist_e()

        sigma_s = ds.std()
        sigma_e = de.std()
        var_w = 2.0 * params.k * params.N * (sigma_s ** 2) * (sigma_e ** 2) + (sigma_e ** 2)
        z_approx = (params.q / 4.0) / math.sqrt(max(var_w, 1e-12))

        return np.array(
            [
                math.log2(params.N),
                float(params.k),
                math.log2(params.n_eff),
                math.log2(params.q),
                float(math.ceil(math.log2(params.q))),
                1.0 if params.chi_s.family == "cbd" else 0.0,
                1.0 if params.chi_s.family == "discrete_gaussian" else 0.0,
                sigma_s,
                math.log(max(sigma_s, 1e-9)),
                ds.shannon_entropy_bits(),
                float(ds.support_bounds()[1]),
                1.0 if params.chi_e.family == "cbd" else 0.0,
                1.0 if params.chi_e.family == "discrete_gaussian" else 0.0,
                sigma_e,
                math.log(max(sigma_e, 1e-9)),
                de.shannon_entropy_bits(),
                float(de.support_bounds()[1]),
                math.log(max(sigma_e, 1e-9) / max(sigma_s, 1e-9)),
                min(z_approx, 200.0),
                math.log(max(z_approx, 1e-9)),
            ],
            dtype=np.float32,
        )

    def encode_batch(self, params_list: Sequence[ModuleLWEParams]) -> np.ndarray:
        return np.stack([self.encode_features(p) for p in params_list], axis=0)


class ExactEvaluator:
    """Caching exact evaluator for security proxy, DFP upper bound, and communication size."""

    def __init__(
        self,
        lambda_min: float = 128.0,
        max_log2_dfp: float = -128.0,
        sample_mode: str = "conservative_ct",
        prefer_official_estimator: bool = True,
    ) -> None:
        self.lambda_min = float(lambda_min)
        self.max_log2_dfp = float(max_log2_dfp)
        self.sample_mode = sample_mode
        self.prefer_official_estimator = prefer_official_estimator
        self._cache: Dict[Tuple[int, int, int, str, float, str, float], EvaluatedConfig] = {}
        self.unique_eval_count: int = 0
        self.total_call_count: int = 0

    def evaluate(self, params: ModuleLWEParams) -> EvaluatedConfig:
        self.total_call_count += 1
        key = params.key()
        if key in self._cache:
            return self._cache[key]

        dfp_res = evaluate_dfp_exact_convolution(params)
        sec_res = estimate_security(
            params,
            sample_mode=self.sample_mode,
            prefer_official_estimator=self.prefer_official_estimator,
        )
        sizes = compute_communication_sizes(params)

        raw_log2 = dfp_res.union_bound_log2_dfp
        clamped_log2 = (
            LOG2_DFP_FLOOR
            if (not math.isfinite(raw_log2) or raw_log2 < LOG2_DFP_FLOOR)
            else min(0.0, raw_log2)
        )
        feasible = (
            sec_res.supported
            and (sec_res.lambda_proxy_rop_log2 >= self.lambda_min)
            and (clamped_log2 <= self.max_log2_dfp)
        )

        rec = EvaluatedConfig(
            params=params,
            lambda_proxy_rop_log2=sec_res.lambda_proxy_rop_log2,
            lambda_proxy_core_svp_c=sec_res.lambda_proxy_core_svp_c,
            best_attack=sec_res.best_attack,
            best_bkz_beta=sec_res.best_bkz_beta,
            best_memory_log2=sec_res.best_memory_log2,
            union_bound_log2_dfp_raw=raw_log2,
            union_bound_log2_dfp_clamped=clamped_log2,
            deterministic_zero_failure=dfp_res.deterministic_zero_failure,
            dfp_method=dfp_res.method,
            noise_std_exact=dfp_res.noise_std_exact,
            pk_bytes=sizes["pk_bytes"],
            ct_bytes=sizes["ct_bytes"],
            total_comm_bytes=sizes["total_comm_bytes"],
            feasible=feasible,
        )
        self._cache[key] = rec
        self.unique_eval_count += 1
        return rec

    def reset_counters(self) -> None:
        self._cache.clear()
        self.unique_eval_count = 0
        self.total_call_count = 0


def build_design_space_from_config(cfg: Dict[str, object]) -> DesignSpace:
    ds_cfg = cfg["design_space"]
    dist_cfg = ds_cfg["distributions"]
    return DesignSpace(
        N_values=ds_cfg["N_values"],
        k_values=ds_cfg["k_values"],
        q_values=ds_cfg["q_values"],
        cbd_eta_values=dist_cfg["cbd_eta_values"],
        gaussian_sigma_values=dist_cfg["gaussian_sigma_values"],
        tail_sigma_mult=float(ds_cfg.get("gaussian_tail_sigma_mult", 12.0)),
    )


def records_to_dataframe(records: Sequence[EvaluatedConfig]) -> pd.DataFrame:
    return pd.DataFrame([r.to_flat_dict() for r in records])
