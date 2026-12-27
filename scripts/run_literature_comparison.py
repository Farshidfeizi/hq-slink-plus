"""Multi-seed benchmark on standard literature datasets (Iris, Wine, Breast Cancer) in Qiskit Aer."""

from __future__ import annotations

import os
import sys
import warnings
from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import silhouette_score, v_measure_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hq_slink import (
    QuantumJaccardEstimator,
    classical_single_linkage,
    evaluate_clustering,
    hq_slink_improved,
)


def thermometer_encode(X: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """Encode continuous features into binary thermometer vectors (Jaccard = Ruzicka rank-disparity)."""
    n, d = X.shape
    out = np.zeros((n, d * n_bins), dtype=np.uint8)
    for j in range(d):
        qs = np.quantile(X[:, j], np.linspace(0.0, 1.0, n_bins + 2)[1:-1])
        for b, th in enumerate(qs):
            out[:, j * n_bins + b] = (X[:, j] >= th).astype(np.uint8)
    row_zero = out.sum(axis=1) == 0
    if np.any(row_zero):
        out[row_zero, 0] = 1
    return out


def cluster_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Optimal Hungarian alignment accuracy between cluster IDs and ground-truth labels."""
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    cost = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    for i, c in enumerate(classes):
        for j, k in enumerate(clusters):
            cost[i, j] = -int(np.sum((y_true == c) & (y_pred == k)))
    r, c = linear_sum_assignment(cost)
    return float(-cost[r, c].sum() / len(y_true))


def main() -> None:
    warnings.filterwarnings("ignore")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root, "results")
    os.makedirs(results_dir, exist_ok=True)

    m_0, m_max, delta = 64, 2048, 0.05
    seeds = [1, 2, 3, 4, 5]
    rng = np.random.default_rng(42)

    ds_iris = load_iris()
    ds_wine = load_wine()
    ds_bc = load_breast_cancer()
    bc_idx = np.concatenate([rng.choice(np.where(ds_bc.target == c)[0], 75, replace=False) for c in (0, 1)])

    specs = [
        ("Iris", ds_iris.data, ds_iris.target, 3, 8),
        ("Wine", ds_wine.data, ds_wine.target, 3, 8),
        ("Breast Cancer (N=150)", ds_bc.data[bc_idx], ds_bc.target[bc_idx], 2, 6),
    ]

    rows: List[Dict[str, object]] = []
    print("=== Experiment 5: Literature Benchmarks in Qiskit Aer (5 seeds, M_max=2048) ===")

    for name, X_raw, y, k, bins in specs:
        X_bin = thermometer_encode(X_raw, n_bins=bins)
        cls_res = classical_single_linkage(X_bin)
        y_cls = fcluster(cls_res.linkage_matrix, t=k, criterion="maxclust")
        cls_sizes = sorted(Counter(y_cls).values(), reverse=True)
        acc_cls = cluster_accuracy(y, y_cls)
        vm_cls = float(v_measure_score(y, y_cls))
        sil_cls = float(silhouette_score(X_bin.astype(bool), y_cls, metric="jaccard")) if len(np.unique(y_cls)) > 1 else 0.0

        est_stat = QuantumJaccardEstimator(X_bin, mode="qiskit_aer", use_sparse_prep=True, optimization_level=2, seed=42)
        st = est_stat.circuit_resource_stats(0, 1)

        accs, vms, sils, cophs, wrats, aris_c, shots_l, saved_l = [], [], [], [], [], [], [], []
        last_sizes = []
        for s in seeds:
            est = QuantumJaccardEstimator(X_bin, mode="qiskit_aer", fast_ideal_statevector=True, seed=40 + s)
            res = hq_slink_improved(
                est, m_0=m_0, m_max=m_max, delta=delta,
                use_minhash_prefilter=True, refine_mst_edges="order",
            )
            y_hq = fcluster(res.linkage_matrix, t=k, criterion="maxclust")
            last_sizes = sorted(Counter(y_hq).values(), reverse=True)
            rep = evaluate_clustering(
                X_bin, res.linkage_matrix, cls_res.linkage_matrix,
                res.mst_edges, cls_res.mst_edges, res.total_shots, m_max, y, k,
            )
            accs.append(cluster_accuracy(y, y_hq))
            vms.append(float(v_measure_score(y, y_hq)))
            sils.append(float(silhouette_score(X_bin.astype(bool), y_hq, metric="jaccard")) if len(np.unique(y_hq)) > 1 else 0.0)
            cophs.append(rep.cophenetic_vs_classical)
            wrats.append(rep.mst_true_weight_ratio)
            aris_c.append(rep.ari_vs_classical)
            shots_l.append(rep.total_shots)
            saved_l.append(rep.shots_saved_pct)

        row = {
            "Dataset": name,
            "N": len(y),
            "Binary Dim (d)": X_bin.shape[1],
            "Qubits (2n)": st["qubits"],
            "Des Depth": st["depth"],
            "Des CX": st["cx_count"],
            "Classical SLINK Acc": round(acc_cls, 4),
            "Classical SLINK VM": round(vm_cls, 4),
            "Classical SLINK Sil": round(sil_cls, 4),
            "Classical Cluster Sizes": str(cls_sizes),
            "HQ-SLINK+ Acc Mean": round(float(np.mean(accs)), 4),
            "HQ-SLINK+ VM Mean": round(float(np.mean(vms)), 4),
            "HQ-SLINK+ Sil Mean": round(float(np.mean(sils)), 4),
            "ARI_SLINK Mean": round(float(np.mean(aris_c)), 4),
            "Coph Mean": round(float(np.mean(cophs)), 4),
            "Coph Std": round(float(np.std(cophs)), 4),
            "W_Ratio Mean": round(float(np.mean(wrats)), 4),
            "HQ Cluster Sizes": str(last_sizes),
            "Shots Mean": int(round(float(np.mean(shots_l)))),
            "Shots Std": int(round(float(np.std(shots_l)))),
            "Saved Mean (%)": round(float(np.mean(saved_l)), 2),
        }
        rows.append(row)
        print(
            f"  {name:22s} ({st['qubits']:2d}q, depth={st['depth']:3d}, CX={st['cx_count']:3d}) | "
            f"ClsSLINK(Acc={acc_cls:.3f}, VM={vm_cls:.3f}, sizes={cls_sizes}) | "
            f"HQ+(Acc={row['HQ-SLINK+ Acc Mean']:.3f}, VM={row['HQ-SLINK+ VM Mean']:.3f}, Sil={row['HQ-SLINK+ Sil Mean']:.3f}, "
            f"ARI_s={row['ARI_SLINK Mean']:.3f}, Coph={row['Coph Mean']:.4f}+/-{row['Coph Std']:.4f}, W_rat={row['W_Ratio Mean']:.4f}, "
            f"sizes={last_sizes}, Shots={row['Shots Mean']} [{row['Saved Mean (%)']:.2f}% saved])"
        )

    df = pd.DataFrame(rows)
    out_path = os.path.join(results_dir, "exp5_literature_datasets_aer.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved literature benchmark results to: {out_path}")


if __name__ == "__main__":
    main()
