"""Statistical confidence bounds and Jaccard distance reconstruction for HQ-SLINK."""

from __future__ import annotations

import math
from typing import Literal, Tuple

import numpy as np
from scipy.stats import beta

BoundMethod = Literal["hoeffding", "clopper_pearson", "empirical_bernstein"]


def exact_jaccard_distance(x_i: np.ndarray, x_j: np.ndarray) -> float:
    """Compute exact classical Jaccard distance between two binary vectors."""
    inter = float(np.dot(x_i, x_j))
    w_i = float(np.sum(x_i))
    w_j = float(np.sum(x_j))
    union = w_i + w_j - inter
    if union <= 0.0:
        return 0.0
    return 1.0 - inter / union


def l1_jaccard_lower_bound(w_i: float, w_j: float) -> float:
    """Exact deterministic lower bound on Jaccard distance from L1 norms alone.

    Since x_i, x_j in {0, 1}^d satisfy x_i . x_j <= min(w_i, w_j),
    d_J(x_i, x_j) >= 1 - min(w_i, w_j) / max(w_i, w_j) = |w_i - w_j| / max(w_i, w_j).
    """
    max_w = max(w_i, w_j)
    if max_w <= 0.0:
        return 0.0
    min_w = min(w_i, w_j)
    return 1.0 - (min_w / max_w)


def max_feasible_overlap(w_i: float, w_j: float) -> float:
    """Exact algebraic upper bound p_max = min(w_i, w_j) / max(w_i, w_j) on fidelity p_ij."""
    max_w = max(w_i, w_j)
    if max_w <= 0.0:
        return 1.0
    min_w = min(w_i, w_j)
    return min_w / max_w


def jaccard_from_p(p: float, w_i: float, w_j: float, clip_pmax: bool = True) -> float:
    """Reconstruct Jaccard distance d_J(p) from state overlap fidelity p in [0, 1] (Eq. 6)."""
    if w_i <= 0.0 and w_j <= 0.0:
        return 0.0
    if w_i <= 0.0 or w_j <= 0.0:
        return 1.0
    upper_p = max_feasible_overlap(w_i, w_j) if clip_pmax else 1.0
    p_clamped = min(max(p, 0.0), upper_p)
    inner = math.sqrt(p_clamped * w_i * w_j)
    denom = w_i + w_j - inner
    if denom <= 0.0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - inner / denom))


def jaccard_sensitivity(p: float, w_i: float, w_j: float) -> float:
    """Compute |d(d_J)/dp| sensitivity factor from Eq. (9)."""
    if p <= 0.0 or w_i <= 0.0 or w_j <= 0.0:
        return float("inf")
    prod_sqrt = math.sqrt(w_i * w_j)
    denom_inner = w_i + w_j - math.sqrt(p) * prod_sqrt
    if denom_inner <= 0.0:
        return float("inf")
    return ((w_i + w_j) * prod_sqrt) / (2.0 * math.sqrt(p) * (denom_inner**2))


def hoeffding_radius(shots: int, delta: float, value_range: float = 2.0) -> float:
    """Two-sided Hoeffding radius for bounded variables of width `value_range`.

    For parity outcomes in {-1, +1}, value_range = 2.0, yielding sqrt(2*ln(2/delta)/m) (Eq. 7).
    """
    if shots <= 0:
        return float("inf")
    return value_range * math.sqrt(math.log(2.0 / delta) / (2.0 * shots))


def clopper_pearson_p_bounds(
    even_hits: int,
    shots: int,
    delta: float,
    w_i: float,
    w_j: float,
    clip_pmax: bool = True,
) -> Tuple[float, float, float]:
    """Exact finite-sample Clopper-Pearson binomial confidence interval for fidelity p_ij.

    Uses the exact relationship q = Pr(a.b == 0 mod 2) = (1 + p) / 2 in [0.5, 1].
    """
    if shots <= 0:
        p_max = max_feasible_overlap(w_i, w_j) if clip_pmax else 1.0
        return 0.0, 0.0, p_max

    q_hat = even_hits / shots
    p_hat = 2.0 * q_hat - 1.0

    alpha = delta / 2.0
    q_low = 0.0 if even_hits == 0 else float(beta.ppf(alpha, even_hits, shots - even_hits + 1))
    q_high = 1.0 if even_hits == shots else float(beta.ppf(1.0 - alpha, even_hits + 1, shots - even_hits))

    p_max = max_feasible_overlap(w_i, w_j) if clip_pmax else 1.0
    p_hat_clipped = min(max(p_hat, 0.0), p_max)
    p_low = min(max(2.0 * q_low - 1.0, 0.0), p_max)
    p_high = min(max(2.0 * q_high - 1.0, 0.0), p_max)
    return p_hat_clipped, p_low, p_high


def empirical_bernstein_p_bounds(
    sum_y: float,
    sum_y2: float,
    shots: int,
    delta: float,
    w_i: float,
    w_j: float,
    abs_bound: float = 1.0,
    clip_pmax: bool = True,
) -> Tuple[float, float, float]:
    """Maurer & Pontil (2009) finite-sample Empirical Bernstein interval for p_ij.

    Valid both for standard {-1, +1} shots (abs_bound=1.0) and for REM-weighted shots
    in [-abs_bound, +abs_bound].
    """
    p_max = max_feasible_overlap(w_i, w_j) if clip_pmax else 1.0
    if shots <= 1:
        p_hat = min(max(sum_y / max(shots, 1), 0.0), p_max)
        return p_hat, 0.0, p_max

    mean_y = sum_y / shots
    # Unbiased sample variance: (sum_y2 - shots * mean_y^2) / (shots - 1)
    ss = max(0.0, sum_y2 - shots * (mean_y**2))
    sample_var = ss / (shots - 1)

    # Combine Empirical Bernstein (Maurer & Pontil 2009) with Hoeffding under a clean
    # delta/2 + delta/2 union bound so min(eps_EB, eps_H) strictly preserves 1 - delta coverage.
    delta_half = 0.5 * delta
    log_term = math.log(4.0 / delta_half)
    value_range = 2.0 * abs_bound
    eps_eb = math.sqrt((2.0 * sample_var * log_term) / shots) + (7.0 * value_range * log_term) / (
        3.0 * (shots - 1)
    )
    eps = min(eps_eb, hoeffding_radius(shots, delta_half, value_range=value_range))

    p_hat_clipped = min(max(mean_y, 0.0), p_max)
    p_low = min(max(mean_y - eps, 0.0), p_max)
    p_high = min(max(mean_y + eps, 0.0), p_max)
    return p_hat_clipped, p_low, p_high


def compute_jaccard_bounds(
    *,
    even_hits: int,
    shots: int,
    w_i: float,
    w_j: float,
    delta: float,
    method: BoundMethod = "clopper_pearson",
    clip_pmax: bool = True,
    sum_y: float | None = None,
    sum_y2: float | None = None,
    abs_bound: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Compute (p_hat, d_hat_J, L_J, U_J) for an edge given accumulated measurements."""
    p_max = max_feasible_overlap(w_i, w_j) if clip_pmax else 1.0
    if shots <= 0:
        d_lb = l1_jaccard_lower_bound(w_i, w_j) if clip_pmax else 0.0
        return 0.0, 0.5 * (d_lb + 1.0), d_lb, 1.0

    if method == "hoeffding":
        if sum_y is not None:
            raw_p = sum_y / shots
        else:
            raw_p = 2.0 * (even_hits / shots) - 1.0
        eps = hoeffding_radius(shots, delta, value_range=2.0 * abs_bound)
        p_hat = min(max(raw_p, 0.0), p_max)
        p_low = min(max(raw_p - eps, 0.0), p_max)
        p_high = min(max(raw_p + eps, 0.0), p_max)
    elif method == "clopper_pearson" and abs_bound == 1.0 and sum_y is None:
        p_hat, p_low, p_high = clopper_pearson_p_bounds(
            even_hits=even_hits,
            shots=shots,
            delta=delta,
            w_i=w_i,
            w_j=w_j,
            clip_pmax=clip_pmax,
        )
    else:
        sy = sum_y if sum_y is not None else float(2 * even_hits - shots)
        sy2 = sum_y2 if sum_y2 is not None else float(shots)
        p_hat, p_low, p_high = empirical_bernstein_p_bounds(
            sum_y=sy,
            sum_y2=sy2,
            shots=shots,
            delta=delta,
            w_i=w_i,
            w_j=w_j,
            abs_bound=abs_bound,
            clip_pmax=clip_pmax,
        )

    d_hat = jaccard_from_p(p_hat, w_i, w_j, clip_pmax=clip_pmax)
    # Note: d_J(p) is strictly decreasing in p, so L_J comes from p_high and U_J from p_low.
    L_j = jaccard_from_p(p_high, w_i, w_j, clip_pmax=clip_pmax)
    U_j = jaccard_from_p(p_low, w_i, w_j, clip_pmax=clip_pmax)
    return p_hat, d_hat, L_j, U_j
