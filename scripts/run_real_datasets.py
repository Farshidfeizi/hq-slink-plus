"""Multi-seed benchmark on four real public datasets in Qiskit Aer."""

from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hq_slink import (
    QuantumJaccardEstimator,
    classical_minhash_slink,
    classical_single_linkage,
    evaluate_clustering,
    hq_slink_exact_pac,
    hq_slink_improved,
    hq_slink_paper,
    load_real_20newsgroups,
    load_real_sklearn_dependencies,
    load_real_uci_digits,
    load_real_uci_zoo,
    successive_elimination_slink,
    uniform_shots_slink,
)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root, "results")
    os.makedirs(results_dir, exist_ok=True)

    m_0, m_max, delta = 64, 2048, 0.05
    seeds = [1, 2, 3, 4, 5]

    datasets = [
        ("UCI Zoo (32x36 OneHot)", *load_real_uci_zoo(n_per_class=8, seed=42), 4),
        ("Scikit-Learn AST Deps", *load_real_sklearn_dependencies(dim=64), 4),
        ("UCI Digits Binarized", *load_real_uci_digits(n_per_class=10, seed=42), 3),
        ("20 Newsgroups BoW", *load_real_20newsgroups(n_per_class=10, dim=256, seed=42), 3),
    ]

    rows: List[Dict[str, object]] = []
    print("=== Experiment 4: Real Public Datasets (Qiskit Aer, 5 seeds, M_max=2048) ===")

    for ds_name, X, y, k in datasets:
        cls_res = classical_single_linkage(X)
        cls_rep = evaluate_clustering(
            X, cls_res.linkage_matrix, cls_res.linkage_matrix,
            cls_res.mst_edges, cls_res.mst_edges, 0, m_max, y, k,
        )
        est_stat_d = QuantumJaccardEstimator(X, mode="qiskit_aer", swap_type="destructive", use_sparse_prep=True, optimization_level=2, seed=42)
        est_stat_s = QuantumJaccardEstimator(X, mode="qiskit_aer", swap_type="standard", use_sparse_prep=False, optimization_level=2, seed=42)
        st_d = est_stat_d.circuit_resource_stats(0, 1)
        st_s = est_stat_s.circuit_resource_stats(0, 1)

        n_samples, dim = X.shape
        avg_l1 = float(X.sum(axis=1).mean())
        print(f"\n--- {ds_name} | N={n_samples}, d={dim}, avg_L1={avg_l1:.1f} | Des-SWAP({st_d['qubits']}q): depth={st_d['depth']}, CX={st_d['cx_count']} | Std-SWAP({st_s['qubits']}q): depth={st_s['depth']}, CX={st_s['cx_count']} ---")
        print(f"  Classical Exact SLINK      | ARI_True={cls_rep.ari_vs_true:.3f} (intrinsic single-linkage separability)")

        rows.append({
            "Dataset": ds_name,
            "N": n_samples,
            "Dim (d)": dim,
            "Qubits (2n)": st_d["qubits"],
            "Des CX": st_d["cx_count"],
            "Std CX": st_s["cx_count"],
            "Method": "Classical Exact SLINK",
            "Coph Mean": 1.0000,
            "Coph Std": 0.0000,
            "Tau Mean": 1.0000,
            "W_Ratio Mean": 1.0000,
            "ARI_SLINK Mean": 1.000,
            "ARI_True Mean": round(cls_rep.ari_vs_true, 3),
            "Shots Mean": 0,
            "Shots Std": 0,
            "Saved Mean (%)": 100.00,
            "Saved Std (%)": 0.00,
        })

        for label, runner in [
            ("Classical MinHash+SLINK", None),
            ("Uniform (Des-SWAP)", lambda e: uniform_shots_slink(e, m_max=m_max)),
            ("Vanilla Hoeffding+RR", lambda e: hq_slink_paper(e, m_0=m_0, m_max=m_max, delta=delta)),
            ("SuccElim (UB)", lambda e: successive_elimination_slink(e, m_0=m_0, m_max=m_max, delta=delta, union_bound=True)),
            ("HQ-SLINK+ Exact-PAC (UB)", lambda e: hq_slink_exact_pac(e, m_0=m_0, m_max=m_max, delta=delta, refine_mst_edges="order")),
            ("HQ-SLINK+ Fast+MinHash", lambda e: hq_slink_improved(e, m_0=m_0, m_max=m_max, delta=delta, use_minhash_prefilter=True, refine_mst_edges="order")),
        ]:
            cophs, taus, wrats, aris_c, aris_t, shots_l, saved_l = [], [], [], [], [], [], []
            for s in seeds:
                if runner is None:
                    res = classical_minhash_slink(X, seed=40 + s)
                else:
                    est = QuantumJaccardEstimator(X, mode="qiskit_aer", fast_ideal_statevector=True, seed=40 + s)
                    res = runner(est)
                rep = evaluate_clustering(
                    X, res.linkage_matrix, cls_res.linkage_matrix,
                    res.mst_edges, cls_res.mst_edges, res.total_shots, m_max, y, k,
                )
                cophs.append(rep.cophenetic_vs_classical)
                taus.append(rep.kendall_tau_vs_classical)
                wrats.append(rep.mst_true_weight_ratio)
                aris_c.append(rep.ari_vs_classical)
                aris_t.append(rep.ari_vs_true)
                shots_l.append(rep.total_shots)
                saved_l.append(rep.shots_saved_pct)

            row = {
                "Dataset": ds_name,
                "N": n_samples,
                "Dim (d)": dim,
                "Qubits (2n)": st_d["qubits"],
                "Des CX": st_d["cx_count"],
                "Std CX": st_s["cx_count"],
                "Method": label,
                "Coph Mean": round(float(np.mean(cophs)), 4),
                "Coph Std": round(float(np.std(cophs)), 4),
                "Tau Mean": round(float(np.mean(taus)), 4),
                "W_Ratio Mean": round(float(np.mean(wrats)), 4),
                "ARI_SLINK Mean": round(float(np.mean(aris_c)), 3),
                "ARI_True Mean": round(float(np.mean(aris_t)), 3),
                "Shots Mean": int(round(float(np.mean(shots_l)))),
                "Shots Std": int(round(float(np.std(shots_l)))),
                "Saved Mean (%)": round(float(np.mean(saved_l)), 2),
                "Saved Std (%)": round(float(np.std(saved_l)), 2),
            }
            rows.append(row)
            print(
                f"  {label:26s} | Coph={row['Coph Mean']:.4f}+/-{row['Coph Std']:.4f} | "
                f"Tau={row['Tau Mean']:.3f} | W_rat={row['W_Ratio Mean']:.4f} | "
                f"ARI_s={row['ARI_SLINK Mean']:.3f} | ARI_t={row['ARI_True Mean']:.3f} | "
                f"Shots={row['Shots Mean']:7d} ({row['Saved Mean (%)']:5.2f}%)"
            )

    df = pd.DataFrame(rows)
    out_path = os.path.join(results_dir, "exp4_real_datasets_aer.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved real-dataset results to: {out_path}")


if __name__ == "__main__":
    main()
