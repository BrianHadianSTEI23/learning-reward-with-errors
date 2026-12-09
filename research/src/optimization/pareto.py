"""Pareto dominance, archive maintenance, and exact 3D hypervolume indicator.

Optimization objectives for experimental Module-LWE parameter vector x:
  1. Maximize lambda_proxy_rop_log2(x)
  2. Minimize union_bound_log2_dfp_clamped(x)
  3. Minimize total_comm_bytes(x)

Feasibility constraints:
  lambda_proxy_rop_log2(x) >= lambda_min
  union_bound_log2_dfp_clamped(x) <= max_log2_dfp
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from research.src.surrogate.dataset import EvaluatedConfig, LOG2_DFP_FLOOR

# Fixed normalization bounds for exact 3D hypervolume computation in [0, 1]^3
# Reference point in minimization space is r = (1.0, 1.0, 1.0), corresponding to:
#   lambda = 128.0 bits, log2_dfp = -128.0, size = 6000 bytes.
HV_LAMBDA_MIN = 128.0
HV_LAMBDA_MAX = 420.0
HV_DFP_MIN = LOG2_DFP_FLOOR  # -500.0
HV_DFP_MAX = -128.0
HV_SIZE_MIN = 600.0
HV_SIZE_MAX = 6000.0


def objective_vector_min(rec: EvaluatedConfig) -> Tuple[float, float, float]:
    """Raw 3D minimization objective vector (-lambda_proxy, log2_dfp_clamped, size)."""
    return (
        -rec.lambda_proxy_rop_log2,
        rec.union_bound_log2_dfp_clamped,
        float(rec.total_comm_bytes),
    )


def normalized_min_objectives(
    rec: EvaluatedConfig,
    lambda_min: float = HV_LAMBDA_MIN,
    max_log2_dfp: float = HV_DFP_MAX,
) -> Tuple[float, float, float]:
    """Map a feasible record to minimization coordinates in [0, 1]^3 (lower is better)."""
    f1 = 1.0 - (rec.lambda_proxy_rop_log2 - lambda_min) / (HV_LAMBDA_MAX - lambda_min)
    f2 = (rec.union_bound_log2_dfp_clamped - HV_DFP_MIN) / (max_log2_dfp - HV_DFP_MIN)
    f3 = (float(rec.total_comm_bytes) - HV_SIZE_MIN) / (HV_SIZE_MAX - HV_SIZE_MIN)
    return (
        float(np.clip(f1, 0.0, 1.0)),
        float(np.clip(f2, 0.0, 1.0)),
        float(np.clip(f3, 0.0, 1.0)),
    )


def dominates(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    """Return True iff minimization vector `a` Pareto-dominates `b`."""
    return (a[0] <= b[0] and a[1] <= b[1] and a[2] <= b[2]) and (
        a[0] < b[0] or a[1] < b[1] or a[2] < b[2]
    )


def extract_pareto_front(records: Sequence[EvaluatedConfig]) -> List[EvaluatedConfig]:
    """Return unique feasible non-dominated records sorted by Size ascending."""
    feasible_by_key: Dict[Tuple[object, ...], EvaluatedConfig] = {}
    for rec in records:
        if rec.feasible:
            feasible_by_key[rec.params.key()] = rec

    feasible = list(feasible_by_key.values())
    objs = [objective_vector_min(r) for r in feasible]
    front: List[EvaluatedConfig] = []
    for i, r_i in enumerate(feasible):
        o_i = objs[i]
        is_dom = False
        for j, o_j in enumerate(objs):
            if i != j and dominates(o_j, o_i):
                is_dom = True
                break
        if not is_dom:
            front.append(r_i)

    front.sort(key=lambda r: (r.total_comm_bytes, -r.lambda_proxy_rop_log2, r.union_bound_log2_dfp_clamped))
    return front


def _hypervolume_2d_area(points_xy: List[Tuple[float, float]]) -> float:
    """Exact 2D hypervolume dominated by `points_xy` in [0, 1]^2 w.r.t. ref (1, 1)."""
    if not points_xy:
        return 0.0
    pts = sorted(points_xy, key=lambda p: (p[0], p[1]))
    area = 0.0
    best_y = 1.0
    prev_x = pts[0][0]
    for x, y in pts:
        if x > prev_x and best_y < 1.0:
            area += (x - prev_x) * (1.0 - best_y)
        if y < best_y:
            best_y = y
        prev_x = x
    if prev_x < 1.0 and best_y < 1.0:
        area += (1.0 - prev_x) * (1.0 - best_y)
    return area


def compute_hypervolume_3d(
    records: Sequence[EvaluatedConfig],
    lambda_min: float = HV_LAMBDA_MIN,
    max_log2_dfp: float = HV_DFP_MAX,
) -> float:
    """Compute exact 3D hypervolume of feasible Pareto front in normalized [0, 1]^3."""
    front = extract_pareto_front(records)
    if not front:
        return 0.0
    pts = [normalized_min_objectives(r, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp) for r in front]
    pts = [p for p in pts if p[0] < 1.0 and p[1] < 1.0 and p[2] < 1.0]
    if not pts:
        return 0.0

    pts.sort(key=lambda p: p[2])
    hv = 0.0
    active_xy: List[Tuple[float, float]] = []
    n = len(pts)
    i = 0
    while i < n:
        z_curr = pts[i][2]
        while i < n and pts[i][2] == z_curr:
            active_xy.append((pts[i][0], pts[i][1]))
            i += 1
        z_next = pts[i][2] if i < n else 1.0
        if z_next > z_curr:
            hv += _hypervolume_2d_area(active_xy) * (z_next - z_curr)
    return float(hv)


def constraint_violation(
    rec: EvaluatedConfig,
    lambda_min: float = HV_LAMBDA_MIN,
    max_log2_dfp: float = HV_DFP_MAX,
) -> float:
    """Non-negative constraint violation magnitude (0.0 iff feasible)."""
    v_sec = max(0.0, lambda_min - rec.lambda_proxy_rop_log2) / 100.0
    v_dfp = max(0.0, rec.union_bound_log2_dfp_clamped - max_log2_dfp) / 100.0
    return v_sec + v_dfp


def best_balanced_candidate(
    front: Sequence[EvaluatedConfig],
    lambda_min: float = HV_LAMBDA_MIN,
    max_log2_dfp: float = HV_DFP_MAX,
) -> EvaluatedConfig | None:
    """Select the Pareto knee candidate minimizing Euclidean distance to utopia (0,0,0)."""
    if not front:
        return None
    return min(
        front,
        key=lambda r: sum(v * v for v in normalized_min_objectives(r, lambda_min, max_log2_dfp)),
    )
