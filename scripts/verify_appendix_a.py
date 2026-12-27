"""Verification script for Appendix A (N=4, d=4) using Qiskit Aer (seed=42 trace + 20-seed stats)."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hq_slink import (
    QuantumJaccardEstimator,
    classical_single_linkage,
    evaluate_clustering,
    hq_slink_exact_pac,
    hq_slink_improved,
    hq_slink_paper,
    make_appendix_a_dataset,
    report_to_dict,
    uniform_shots_slink,
)


def main() -> None:
    X, y = make_appendix_a_dataset()
    m_0, m_max, delta = 64, 512, 0.05

    cls_res = classical_single_linkage(X, start_node=0)
    print("=== Classical SLINK (Ground Truth) ===")
    for u, v, d in sorted(cls_res.mst_edges, key=lambda e: e[2]):
        print(f"  Edge (x_{u+1}, x_{v+1}): exact d_J = {d:.4f}")

    configs = [
        ("Uniform Allocation (Aer)", lambda est: uniform_shots_slink(est, m_max=m_max)),
        ("Vanilla Hoeffding+RR (Aer)", lambda est: hq_slink_paper(est, m_0=m_0, m_max=m_max, delta=delta)),
        ("HQ-SLINK+ Exact-PAC (order)", lambda est: hq_slink_exact_pac(est, m_0=m_0, m_max=m_max, delta=delta, refine_mst_edges="order")),
        ("HQ-SLINK+ Exact-PAC (full)", lambda est: hq_slink_exact_pac(est, m_0=m_0, m_max=m_max, delta=delta, refine_mst_edges="full")),
        ("HQ-SLINK+ Fast (m_orth=128, full)", lambda est: hq_slink_improved(est, m_0=m_0, m_max=m_max, delta=delta, orthogonal_cap_shots=128, refine_mst_edges="full")),
    ]

    print("\n=== Single Trace (seed=42) ===")
    for name, fn in configs:
        est = QuantumJaccardEstimator(X, mode="qiskit_aer", fast_ideal_statevector=False, seed=42)
        res = fn(est)
        rep = evaluate_clustering(
            X=X, Z=res.linkage_matrix, Z_classical=cls_res.linkage_matrix,
            mst_edges=res.mst_edges, mst_edges_classical=cls_res.mst_edges,
            total_shots=res.total_shots, m_max=m_max, y_true=y, n_clusters=2,
        )
        edge_str = ", ".join(
            f"(x_{min(u,v)+1},x_{max(u,v)+1})={d:.4f}({res.edge_shots_map.get((min(u,v),max(u,v)), m_max)})"
            for u, v, d in sorted(res.mst_edges, key=lambda e: e[2])
        )
        print(f"  {name:34s} | {edge_str} | Coph={rep.cophenetic_vs_classical:.4f} | tau={rep.kendall_tau_vs_classical:.4f} | W_rat={rep.mst_true_weight_ratio:.4f} | Shots={rep.total_shots} ({rep.shots_saved_pct:.2f}% saved)")

    print("\n=== 20-Seed Summary in Qiskit Aer (Mean +/- Std) ===")
    for name, fn in configs:
        d12s, d34s, d23s, cophs, wrats, shots_l, saved_l = [], [], [], [], [], [], []
        for s in range(20):
            est = QuantumJaccardEstimator(X, mode="qiskit_aer", fast_ideal_statevector=False, seed=s)
            res = fn(est)
            rep = evaluate_clustering(
                X=X, Z=res.linkage_matrix, Z_classical=cls_res.linkage_matrix,
                mst_edges=res.mst_edges, mst_edges_classical=cls_res.mst_edges,
                total_shots=res.total_shots, m_max=m_max, y_true=y, n_clusters=2,
            )
            emap = {(min(u, v), max(u, v)): d for u, v, d in res.mst_edges}
            d12s.append(emap.get((0, 1), np.nan))
            d34s.append(emap.get((2, 3), np.nan))
            d23s.append(sorted(res.mst_edges, key=lambda e: e[2])[-1][2])
            cophs.append(rep.cophenetic_vs_classical)
            wrats.append(rep.mst_true_weight_ratio)
            shots_l.append(rep.total_shots)
            saved_l.append(rep.shots_saved_pct)
        print(
            f"  {name:34s} | d12={np.nanmean(d12s):.4f}+/-{np.nanstd(d12s):.4f} | "
            f"d34={np.nanmean(d34s):.4f}+/-{np.nanstd(d34s):.4f} | "
            f"d_bridge={np.mean(d23s):.4f}+/-{np.std(d23s):.4f} | "
            f"Coph={np.mean(cophs):.4f}+/-{np.std(cophs):.4f} | "
            f"W_rat={np.mean(wrats):.4f} | Shots={np.mean(shots_l):.0f}+/-{np.std(shots_l):.0f} ({np.mean(saved_l):.2f}%)"
        )


if __name__ == "__main__":
    main()
