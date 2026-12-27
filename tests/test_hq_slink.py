"""Unit tests for HQ-SLINK mathematical invariants, quantum circuits, REM, and clustering."""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hq_slink import (
    QuantumJaccardEstimator,
    TensoredReadoutMitigator,
    classical_minhash_slink,
    classical_single_linkage,
    clopper_pearson_p_bounds,
    compute_jaccard_bounds,
    evaluate_clustering,
    exact_jaccard_distance,
    hq_slink_exact_pac,
    hq_slink_improved,
    hq_slink_paper,
    jaccard_from_p,
    jaccard_sensitivity,
    l1_jaccard_lower_bound,
    make_appendix_a_dataset,
    make_asymmetric_crosstalk_noise_model,
    make_chain_binary_clusters,
    make_nisq_noise_model,
    max_feasible_overlap,
    successive_elimination_slink,
)


def test_jaccard_math_and_l1_bounds() -> None:
    x1 = np.array([1, 1, 0, 0], dtype=np.uint8)
    x2 = np.array([1, 1, 1, 0], dtype=np.uint8)
    w1, w2 = float(x1.sum()), float(x2.sum())
    p_true = (float(np.dot(x1, x2)) ** 2) / (w1 * w2)

    assert math.isclose(p_true, 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(max_feasible_overlap(w1, w2), 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(jaccard_from_p(p_true, w1, w2), exact_jaccard_distance(x1, x2), rel_tol=1e-9)
    assert math.isclose(l1_jaccard_lower_bound(w1, w2), 1.0 / 3.0, rel_tol=1e-9)

    # Verify sensitivity formula Eq. (9) numerically via finite difference
    p_test = 0.4
    eps = 1e-6
    num_deriv = abs(jaccard_from_p(p_test + eps, w1, w2) - jaccard_from_p(p_test - eps, w1, w2)) / (2.0 * eps)
    ana_deriv = jaccard_sensitivity(p_test, w1, w2)
    assert math.isclose(num_deriv, ana_deriv, rel_tol=1e-4)


def test_clopper_pearson_tighter_than_hoeffding_near_one() -> None:
    # Near p ~ 0.9, Clopper-Pearson should produce a strictly tighter interval than Hoeffding
    _, _, L_h, U_h = compute_jaccard_bounds(
        even_hits=61, shots=64, w_i=5.0, w_j=5.0, delta=0.05, method="hoeffding", clip_pmax=True
    )
    _, _, L_cp, U_cp = compute_jaccard_bounds(
        even_hits=61, shots=64, w_i=5.0, w_j=5.0, delta=0.05, method="clopper_pearson", clip_pmax=True
    )
    assert (U_cp - L_cp) < (U_h - L_h)
    _, p_low, p_high = clopper_pearson_p_bounds(61, 64, 0.05, 5.0, 5.0)
    assert 0.0 <= p_low <= p_high <= 1.0


def test_tensored_rem_exact_unbiasedness() -> None:
    # Exact symmetric 10% bit-flip readout noise on 2 pairs (4 qubits)
    eps = 0.10
    M = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]], dtype=np.float64)
    rem = TensoredReadoutMitigator.from_confusion_matrices([M, M], [M, M])

    # Check exact observable expectation on noisy distribution of |11>_0 |00>_1 (true SWAP = -1)
    p_ideal = np.zeros(16)
    # In bit order b1 b0 a1 a0 -> pair0=(a0,b0)=(1,1), pair1=(a1,b1)=(0,0) -> b_str="01", a_str="01"
    # Wait: test via evaluate_counts on synthetic noisy counts for a simple 1-pair case
    rem1 = TensoredReadoutMitigator.from_confusion_matrices([M], [M])
    # True state (a=1, b=1) => ideal SWAP = -1. Noisy probabilities for (b, a):
    scale = 100000
    counts = {
        "0 0": int(round(scale * eps * eps)),
        "0 1": int(round(scale * eps * (1 - eps))),
        "1 0": int(round(scale * (1 - eps) * eps)),
        "1 1": int(round(scale * (1 - eps) * (1 - eps))),
    }
    _, tot, sum_y, _ = rem1.evaluate_counts(counts)
    assert abs((sum_y / tot) - (-1.0)) < 1e-3


def test_destructive_swap_qiskit_aer_ideal_and_noisy_rem() -> None:
    X, _ = make_appendix_a_dataset()
    est_ideal = QuantumJaccardEstimator(X, mode="qiskit_aer", fast_ideal_statevector=False, seed=42)
    hits, tot, _, _ = est_ideal.sample_edges([(0, 1, 2048)])[0]
    p_hat = 2.0 * (hits / tot) - 1.0
    assert abs(p_hat - (2.0 / 3.0)) < 0.06

    noise = make_nisq_noise_model(readout_err=0.05, p_1q=0.0, p_2q=0.0)
    est_noisy = QuantumJaccardEstimator(X, mode="qiskit_aer", noise_model=noise, use_rem=False, seed=42)
    est_rem = QuantumJaccardEstimator(X, mode="qiskit_aer", noise_model=noise, use_rem=True, cal_shots=4096, seed=42)

    h_n, t_n, _, _ = est_noisy.sample_edges([(0, 1, 2048)])[0]
    p_noisy = 2.0 * (h_n / t_n) - 1.0
    _, t_r, sy_r, _ = est_rem.sample_edges([(0, 1, 2048)])[0]
    p_rem = sy_r / t_r

    # REM should reduce readout bias significantly relative to unmitigated noisy run
    assert abs(p_rem - (2.0 / 3.0)) < abs(p_noisy - (2.0 / 3.0))


def test_clustering_pipeline_chain_dataset() -> None:
    X, y = make_chain_binary_clusters(n_samples=15, dim=32, n_clusters=3, step_flip=1, noise_prob=0.0, seed=7)
    cls_res = classical_single_linkage(X)
    est = QuantumJaccardEstimator(X, mode="qiskit_aer", fast_ideal_statevector=True, seed=42)

    res_paper = hq_slink_paper(est, m_0=64, m_max=2048, delta=0.05)
    res_imp = hq_slink_improved(est, m_0=64, m_max=2048, delta=0.05)

    rep_paper = evaluate_clustering(
        X, res_paper.linkage_matrix, cls_res.linkage_matrix, res_paper.mst_edges, cls_res.mst_edges, res_paper.total_shots, 2048, y, 3
    )
    rep_imp = evaluate_clustering(
        X, res_imp.linkage_matrix, cls_res.linkage_matrix, res_imp.mst_edges, cls_res.mst_edges, res_imp.total_shots, 2048, y, 3
    )

    assert rep_imp.ari_vs_true == 1.0
    assert rep_imp.cophenetic_vs_classical > 0.95
    assert rep_imp.mst_true_weight_ratio <= 1.05
    assert rep_imp.total_shots <= rep_paper.total_shots


def test_aer_rng_independence_and_standard_vs_destructive_swap() -> None:
    X, _ = make_appendix_a_dataset()
    est_d = QuantumJaccardEstimator(X, mode="qiskit_aer", swap_type="destructive", fast_ideal_statevector=False, seed=42)
    est_s = QuantumJaccardEstimator(X, mode="qiskit_aer", swap_type="standard", fast_ideal_statevector=False, seed=42)

    # Sequential batches on the same pair must NOT return identical repeated shots
    chunks = [est_d.sample_edges([(1, 2, 128)])[0][0] for _ in range(5)]
    assert len(set(chunks)) > 1

    # Standard SWAP Test estimates the same fidelity p_01 = 2/3, with strictly more CNOTs & qubits
    h_s, t_s, _, _ = est_s.sample_edges([(0, 1, 2048)])[0]
    p_std = 2.0 * (h_s / t_s) - 1.0
    assert abs(p_std - (2.0 / 3.0)) < 0.06

    stats_d = est_d.circuit_resource_stats(0, 1)
    stats_s = est_s.circuit_resource_stats(0, 1)
    assert stats_s["qubits"] == stats_d["qubits"] + 1
    assert stats_s["cx_count"] > stats_d["cx_count"]


def test_exact_pac_and_baselines_consistency() -> None:
    X, y = make_chain_binary_clusters(n_samples=15, dim=32, n_clusters=3, graded_weights=True, noise_prob=0.0, seed=11)
    cls_res = classical_single_linkage(X)
    mh_res = classical_minhash_slink(X, seed=42)
    est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=42)

    res_se = successive_elimination_slink(est, m_0=64, m_max=2048, delta=0.05)
    res_pac = hq_slink_exact_pac(est, m_0=64, m_max=2048, delta=0.05)
    rep_pac = evaluate_clustering(
        X, res_pac.linkage_matrix, cls_res.linkage_matrix, res_pac.mst_edges, cls_res.mst_edges, res_pac.total_shots, 2048, y, 3
    )
    assert rep_pac.ari_vs_classical == 1.0
    assert rep_pac.mst_true_weight_ratio <= 1.02
    assert res_se.total_shots >= 0 and len(mh_res.mst_edges) == len(X) - 1


if __name__ == "__main__":
    test_jaccard_math_and_l1_bounds()
    test_clopper_pearson_tighter_than_hoeffding_near_one()
    test_tensored_rem_exact_unbiasedness()
    test_destructive_swap_qiskit_aer_ideal_and_noisy_rem()
    test_clustering_pipeline_chain_dataset()
    test_aer_rng_independence_and_standard_vs_destructive_swap()
    test_exact_pac_and_baselines_consistency()
    print("ALL 7 UNIT TESTS PASSED!")
