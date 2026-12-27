"""Evaluation metrics for HQ-SLINK (Section 5.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster
from scipy.spatial.distance import pdist
from scipy.stats import kendalltau
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .bounds import exact_jaccard_distance


@dataclass
class EvaluationReport:
    """Summary of structural, clustering, and quantum shot efficiency metrics."""

    cophenetic_vs_data: float
    cophenetic_vs_classical: float
    kendall_tau_vs_classical: float
    mst_true_weight_ratio: float
    ari_vs_true: float
    nmi_vs_true: float
    ari_vs_classical: float
    nmi_vs_classical: float
    mst_edge_jaccard_overlap: float
    total_shots: int
    uniform_shots_baseline: int
    shot_savings_ratio: float  # total_shots / uniform_shots_baseline
    shots_saved_pct: float  # (1 - shot_savings_ratio) * 100


def exact_condensed_jaccard(X: np.ndarray) -> np.ndarray:
    """Compute condensed pairwise Jaccard distances for N samples."""
    return pdist(X.astype(np.float64), metric="jaccard")


def evaluate_clustering(
    X: np.ndarray,
    Z: np.ndarray,
    Z_classical: np.ndarray,
    mst_edges: Iterable[Tuple[int, int, float]],
    mst_edges_classical: Iterable[Tuple[int, int, float]],
    total_shots: int,
    m_max: int,
    y_true: np.ndarray | None = None,
    n_clusters: int | None = None,
) -> EvaluationReport:
    """Compute all Section 5.3 evaluation metrics against classical SLINK and ground truth."""
    n_samples = X.shape[0]
    condensed = exact_condensed_jaccard(X)

    c_est = cophenet(Z)
    c_cls = cophenet(Z_classical)
    coph_vs_data = float(cophenet(Z, condensed)[0])

    # Guard degenerate constant arrays for Pearson & Kendall correlations
    if np.std(c_est) < 1e-12 or np.std(c_cls) < 1e-12:
        coph_vs_cls = 1.0 if np.allclose(c_est, c_cls) else 0.0
        ktau_vs_cls = 1.0 if np.allclose(c_est, c_cls) else 0.0
    else:
        coph_vs_cls = float(np.corrcoef(c_est, c_cls)[0, 1])
        tau_res = kendalltau(c_est, c_cls).statistic
        ktau_vs_cls = float(tau_res) if np.isfinite(tau_res) else 0.0

    mst_est_list = list(mst_edges)
    mst_cls_list = list(mst_edges_classical)
    w_est_true = sum(exact_jaccard_distance(X[u], X[v]) for u, v, _ in mst_est_list)
    w_cls_true = sum(exact_jaccard_distance(X[u], X[v]) for u, v, _ in mst_cls_list)
    mst_weight_ratio = (w_est_true / w_cls_true) if w_cls_true > 1e-12 else 1.0

    if n_clusters is None:
        if y_true is not None:
            n_clusters = int(len(np.unique(y_true)))
        else:
            n_clusters = 2

    labels_est = fcluster(Z, t=n_clusters, criterion="maxclust")
    labels_cls = fcluster(Z_classical, t=n_clusters, criterion="maxclust")

    ari_vs_cls = float(adjusted_rand_score(labels_cls, labels_est))
    nmi_vs_cls = float(normalized_mutual_info_score(labels_cls, labels_est))

    if y_true is not None:
        ari_vs_true = float(adjusted_rand_score(y_true, labels_est))
        nmi_vs_true = float(normalized_mutual_info_score(y_true, labels_est))
    else:
        ari_vs_true = ari_vs_cls
        nmi_vs_true = nmi_vs_cls

    edges_est = {(min(u, v), max(u, v)) for u, v, _ in mst_est_list}
    edges_cls = {(min(u, v), max(u, v)) for u, v, _ in mst_cls_list}
    union_len = len(edges_est | edges_cls)
    mst_overlap = len(edges_est & edges_cls) / union_len if union_len > 0 else 1.0

    uniform_shots = (n_samples * (n_samples - 1) // 2) * m_max
    ratio = total_shots / uniform_shots if uniform_shots > 0 else 0.0
    saved_pct = (1.0 - ratio) * 100.0

    return EvaluationReport(
        cophenetic_vs_data=coph_vs_data,
        cophenetic_vs_classical=coph_vs_cls,
        kendall_tau_vs_classical=ktau_vs_cls,
        mst_true_weight_ratio=float(mst_weight_ratio),
        ari_vs_true=ari_vs_true,
        nmi_vs_true=nmi_vs_true,
        ari_vs_classical=ari_vs_cls,
        nmi_vs_classical=nmi_vs_cls,
        mst_edge_jaccard_overlap=mst_overlap,
        total_shots=int(total_shots),
        uniform_shots_baseline=int(uniform_shots),
        shot_savings_ratio=float(ratio),
        shots_saved_pct=float(saved_pct),
    )


def report_to_dict(name: str, report: EvaluationReport) -> Dict[str, object]:
    """Convert EvaluationReport to a flat dictionary for DataFrame/table display."""
    return {
        "Method": name,
        "Coph (vs Data)": round(report.cophenetic_vs_data, 4),
        "Coph (vs SLINK)": round(report.cophenetic_vs_classical, 4),
        "Kendall Tau": round(report.kendall_tau_vs_classical, 4),
        "MST Weight Ratio": round(report.mst_true_weight_ratio, 4),
        "ARI (vs True)": round(report.ari_vs_true, 4),
        "NMI (vs True)": round(report.nmi_vs_true, 4),
        "ARI (vs SLINK)": round(report.ari_vs_classical, 4),
        "MST Edge Match": round(report.mst_edge_jaccard_overlap, 4),
        "Total Shots": report.total_shots,
        "Uniform Shots": report.uniform_shots_baseline,
        "Shot Ratio": round(report.shot_savings_ratio, 4),
        "Shots Saved (%)": round(report.shots_saved_pct, 2),
    }
