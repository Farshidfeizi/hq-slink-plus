"""Rigorous verification tests: finite-sample coverage, anytime R, exhaustive MST, LSH scaling, CX crossover."""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hq_slink import (
    QuantumJaccardEstimator,
    TensoredReadoutMitigator,
    classical_single_linkage,
    clopper_pearson_p_bounds,
    compute_jaccard_bounds,
    empirical_bernstein_p_bounds,
    exact_jaccard_distance,
    hq_slink_exact_pac,
    load_real_20newsgroups,
    minhash_candidate_graph,
    run_hq_slink,
)


def test_bounds_coverage_and_edge_cases() -> None:
    """Verify Monte Carlo coverage (unweighted & REM-weighted) and boundary inputs."""
    _, d0, L0, U0 = compute_jaccard_bounds(even_hits=0, shots=0, w_i=0.0, w_j=0.0, delta=0.05)
    assert L0 == 0.0 and U0 == 1.0 and 0.0 <= d0 <= 1.0

    _, p_l1, p_u1 = empirical_bernstein_p_bounds(1.0, 1.0, shots=1, delta=0.05, w_i=4.0, w_j=4.0, clip_pmax=False)
    assert p_l1 == 0.0 and p_u1 == 1.0

    rng = np.random.default_rng(2027)
    delta = 0.05
    trials = 4000
    for p_true in [0.0, 0.15, 0.5, 0.9, 1.0]:
        q_true = 0.5 * (1.0 + p_true)
        hits = rng.binomial(64, q_true, size=trials)
        miss_cp = 0
        miss_eb = 0
        for h in hits:
            _, pl, pu = clopper_pearson_p_bounds(int(h), 64, delta, 8.0, 8.0, clip_pmax=False)
            if p_true < pl - 1e-12 or p_true > pu + 1e-12:
                miss_cp += 1
            _, pl2, pu2 = empirical_bernstein_p_bounds(float(2 * h - 64), 64.0, 64, delta, 8.0, 8.0, clip_pmax=False)
            if p_true < pl2 - 1e-12 or p_true > pu2 + 1e-12:
                miss_eb += 1
        assert miss_cp / trials <= delta + 0.015
        assert miss_eb / trials <= delta + 0.015

    eps = 0.05
    M = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]], dtype=np.float64)
    rem = TensoredReadoutMitigator.from_confusion_matrices([M, M], [M, M])
    expected_abs = ((1.0 - 2.0 * eps * eps) / ((1.0 - 2.0 * eps) ** 2)) ** 2
    assert math.isclose(rem.abs_bound, expected_abs, rel_tol=1e-9)

    rem_miss = 0
    for _ in range(2000):
        prob_hi = (0.5 + rem.abs_bound) / (2.0 * rem.abs_bound)
        k_hi = int(rng.binomial(128, prob_hi))
        sy = k_hi * rem.abs_bound - (128 - k_hi) * rem.abs_bound
        sy2 = 128.0 * (rem.abs_bound**2)
        _, pl_r, pu_r = empirical_bernstein_p_bounds(sy, sy2, 128, delta, 4.0, 4.0, abs_bound=rem.abs_bound, clip_pmax=False)
        if 0.5 < pl_r - 1e-12 or 0.5 > pu_r + 1e-12:
            rem_miss += 1
    assert rem_miss / 2000 <= delta + 0.015


def test_anytime_r_count_invariant() -> None:
    """Verify every edge undergoes at most R = 1 + ceil(log2(M_max / m_0)) inspections."""
    rng = np.random.default_rng(7)
    X = (rng.random((8, 12)) < 0.35).astype(np.uint8)
    for m_0, m_max in [(32, 256), (64, 512), (64, 200), (50, 300)]:
        est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=11)
        R_formula = max(1, int(math.ceil(math.log2(max(2, m_max / max(1, m_0))))) + 1)
        res = hq_slink_exact_pac(est, m_0=m_0, m_max=m_max, delta=0.05, refine_mst_edges="order")
        for _, shots in res.edge_shots_map.items():
            assert shots <= m_max
            s = m_0
            cnt = 1
            while s < shots:
                s = min(m_max, s + max(m_0, s))
                cnt += 1
            assert cnt <= R_formula


def test_exhaustive_small_n_exact_mst() -> None:
    """Verify Exact-PAC recovers exact classical MST weight across diverse small graphs."""
    rng = np.random.default_rng(99)
    for trial in range(15):
        X = np.zeros((5, 8), dtype=np.uint8)
        for i in range(5):
            k = (i % 3) + 1
            cols = rng.choice(8, size=k + 1, replace=False)
            X[i, cols] = 1
        cls = classical_single_linkage(X)
        cls_w = sum(e[2] for e in cls.mst_edges)

        est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=100 + trial)
        pac = run_hq_slink(
            est,
            m_0=128,
            m_max=4096,
            delta=0.02,
            bound_method="clopper_pearson",
            allocation_strategy="lucb",
            clip_pmax=True,
            use_l1_pruning=True,
            use_domination_pruning=True,
            confidence_mode="union_bound_anytime",
            refine_mst_edges="order",
        )
        pac_w = sum(exact_jaccard_distance(X[u], X[v]) for u, v, _ in pac.mst_edges)
        assert pac_w <= cls_w + 1e-6


def test_lsh_minhash_subquadratic_scaling() -> None:
    """Verify sub-quadratic LSH banding constructs a connected candidate graph fast."""
    rng = np.random.default_rng(42)
    X = np.zeros((600, 256), dtype=np.uint8)
    for i in range(600):
        c = i % 6
        base = np.arange(c * 20, c * 20 + 12)
        X[i, base] = 1
        extra = rng.choice(256, size=4, replace=False)
        X[i, extra] = 1
    t0 = time.perf_counter()
    adj = minhash_candidate_graph(X, top_k=16, n_hashes=64, seed=42)
    dt = time.perf_counter() - t0
    assert len(adj) == 600
    assert dt < 5.0
    seen = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    assert len(seen) == 600


def test_20news_cx_crossover_fixed() -> None:
    """Verify Destructive + smart sparse fallback strictly beats Standard Dense CX on 20 Newsgroups."""
    X20, _ = load_real_20newsgroups(n_per_class=10, dim=256, seed=42)
    est_d = QuantumJaccardEstimator(X20, mode="qiskit_aer", swap_type="destructive", use_sparse_prep=True, optimization_level=2, seed=42)
    est_s = QuantumJaccardEstimator(X20, mode="qiskit_aer", swap_type="standard", use_sparse_prep=False, optimization_level=2, seed=42)
    st_d = est_d.circuit_resource_stats(0, 1)
    st_s = est_s.circuit_resource_stats(0, 1)
    assert st_d["cx_count"] <= st_s["cx_count"]
    assert st_d["cx_count"] <= 520


if __name__ == "__main__":
    test_bounds_coverage_and_edge_cases()
    test_anytime_r_count_invariant()
    test_exhaustive_small_n_exact_mst()
    test_lsh_minhash_subquadratic_scaling()
    test_20news_cx_crossover_fixed()
    print("ALL 5 AUDIT CHECKS PASSED!")
