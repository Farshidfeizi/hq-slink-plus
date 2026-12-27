"""Comprehensive multi-seed experimental benchmark suite for HQ-SLINK+."""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List

import matplotlib.pyplot as plt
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
    make_asymmetric_crosstalk_noise_model,
    make_chain_binary_clusters,
    make_heterogeneous_software_dependency_dataset,
    make_nisq_noise_model,
    make_software_dependency_dataset,
    report_to_dict,
    run_hq_slink,
    successive_elimination_slink,
    uniform_shots_slink,
)


def _mean_std_str(vals: List[float], fmt: str = ".4f") -> str:
    m = float(np.mean(vals))
    s = float(np.std(vals))
    return f"{m:{fmt}} +/- {s:{fmt}}"


def run_exp1a_dimension_scaling_aer(results_dir: str) -> pd.DataFrame:
    """Exp 1A: 5-seed dimension scaling (d=16..1024, 8..20q) on graded tie-free chains in Qiskit Aer."""
    print("\n=== Exp 1A: Dimension Scaling on Graded Non-Convex Chains (Qiskit Aer, 5 seeds) ===")
    dims = [16, 64, 256, 1024]
    seeds = [1, 2, 3, 4, 5]
    n_samples, n_clusters = 18, 3
    m_0, m_max, delta = 64, 2048, 0.05
    rows: List[Dict[str, object]] = []

    for d in dims:
        d_seeds = [1, 2, 3] if d >= 1024 else seeds
        method_specs = [
            ("Classical MinHash+SLINK", None),
            ("Uniform (Des-SWAP)", lambda e: uniform_shots_slink(e, m_max=m_max)),
            ("Vanilla Hoeffding+RR", lambda e: hq_slink_paper(e, m_0=m_0, m_max=m_max, delta=delta)),
            ("SuccElim (UB)", lambda e: successive_elimination_slink(e, m_0=m_0, m_max=m_max, delta=delta, union_bound=True)),
            ("HQ-SLINK+ Exact-PAC (UB)", lambda e: hq_slink_exact_pac(e, m_0=m_0, m_max=m_max, delta=delta, refine_mst_edges="order")),
            ("HQ-SLINK+ Fast+MinHash", lambda e: hq_slink_improved(e, m_0=m_0, m_max=m_max, delta=delta, use_minhash_prefilter=True, refine_mst_edges="order")),
        ]
        for label, runner in method_specs:
            cophs, taus, wrats, aris_c, aris_t, shots_l, saved_l = [], [], [], [], [], [], []
            n_q = 0
            for s in d_seeds:
                X, y = make_chain_binary_clusters(
                    n_samples=n_samples, dim=d, n_clusters=n_clusters,
                    noise_prob=0.0, graded_weights=True, seed=100 * d + s,
                )
                cls_res = classical_single_linkage(X)
                if runner is None:
                    res = classical_minhash_slink(X, seed=40 + s)
                    n_q = 0
                else:
                    est = QuantumJaccardEstimator(X, mode="qiskit_aer", fast_ideal_statevector=True, seed=40 + s)
                    n_q = est.total_qubits
                    res = runner(est)
                rep = evaluate_clustering(
                    X, res.linkage_matrix, cls_res.linkage_matrix,
                    res.mst_edges, cls_res.mst_edges, res.total_shots, m_max, y, n_clusters,
                )
                cophs.append(rep.cophenetic_vs_classical)
                taus.append(rep.kendall_tau_vs_classical)
                wrats.append(rep.mst_true_weight_ratio)
                aris_c.append(rep.ari_vs_classical)
                aris_t.append(rep.ari_vs_true)
                shots_l.append(rep.total_shots)
                saved_l.append(rep.shots_saved_pct)

            row = {
                "Dim (d)": d,
                "Qubits (2n)": n_q if n_q > 0 else 2 * int(np.ceil(np.log2(d))),
                "Method": label,
                "Coph Mean": round(float(np.mean(cophs)), 4),
                "Coph Std": round(float(np.std(cophs)), 4),
                "Tau Mean": round(float(np.mean(taus)), 4),
                "Tau Std": round(float(np.std(taus)), 4),
                "MST W_Ratio Mean": round(float(np.mean(wrats)), 4),
                "MST W_Ratio Std": round(float(np.std(wrats)), 4),
                "ARI_SLINK Mean": round(float(np.mean(aris_c)), 3),
                "ARI_True Mean": round(float(np.mean(aris_t)), 3),
                "Shots Mean": int(round(float(np.mean(shots_l)))),
                "Shots Std": int(round(float(np.std(shots_l)))),
                "Saved Mean (%)": round(float(np.mean(saved_l)), 2),
                "Saved Std (%)": round(float(np.std(saved_l)), 2),
            }
            rows.append(row)
            print(
                f"  d={d:4d} ({row['Qubits (2n)']:2d}q) | {label:24s} | "
                f"Coph={row['Coph Mean']:.4f}+/-{row['Coph Std']:.4f} | Tau={row['Tau Mean']:.3f} | "
                f"W_rat={row['MST W_Ratio Mean']:.4f} | ARI_s={row['ARI_SLINK Mean']:.3f} | "
                f"Shots={row['Shots Mean']:6d}+/-{row['Shots Std']:5d} ({row['Saved Mean (%)']:5.2f}%)"
            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "exp1a_dimension_scaling_aer.csv"), index=False)
    return df


def run_exp1b_n_scaling_crossover(results_dir: str) -> pd.DataFrame:
    """Exp 1B: Larger-N scaling (N=20..160, d=256, 5 seeds) & candidate graph crossover."""
    print("\n=== Exp 1B: Dataset-Size N Scaling & O(N log N) Crossover (N=20..160, 5 seeds) ===")
    ns = [20, 40, 80, 120, 160]
    seeds = [1, 2, 3, 4, 5]
    d = 256
    m_0, m_max, delta = 64, 2048, 0.05
    rows: List[Dict[str, object]] = []

    for n in ns:
        total_pairs = n * (n - 1) // 2
        for label, runner in [
            ("Classical MinHash+SLINK", None),
            ("Uniform (N^2 * M_max)", "uniform"),
            ("SuccElim (UB)", "se"),
            ("HQ-SLINK+ Exact-PAC (UB)", "pac"),
            ("HQ-SLINK+ Fast+MinHash", "fast"),
        ]:
            cophs, wrats, aris_t, shots_l, calls_l, saved_l, times_l = [], [], [], [], [], [], []
            for s in seeds:
                X, y = make_heterogeneous_software_dependency_dataset(n_modules=n, dim=d, n_subsystems=4, seed=200 + s)
                t0 = time.perf_counter()
                cls_res = classical_single_linkage(X)
                t_cls = time.perf_counter() - t0

                t1 = time.perf_counter()
                if runner is None:
                    res = classical_minhash_slink(X, seed=40 + s)
                elif runner == "uniform":
                    est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=40 + s)
                    res = uniform_shots_slink(est, m_max=m_max)
                elif runner == "se":
                    est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=40 + s)
                    res = successive_elimination_slink(est, m_0=m_0, m_max=m_max, delta=delta, union_bound=True)
                elif runner == "pac":
                    est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=40 + s)
                    res = hq_slink_exact_pac(est, m_0=m_0, m_max=m_max, delta=delta, refine_mst_edges="order")
                else:
                    est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=40 + s)
                    res = hq_slink_improved(est, m_0=m_0, m_max=m_max, delta=delta, use_minhash_prefilter=True, refine_mst_edges="order")
                elapsed = time.perf_counter() - t1

                rep = evaluate_clustering(
                    X, res.linkage_matrix, cls_res.linkage_matrix,
                    res.mst_edges, cls_res.mst_edges, res.total_shots, m_max, y, 4,
                )
                cophs.append(rep.cophenetic_vs_classical)
                wrats.append(rep.mst_true_weight_ratio)
                aris_t.append(rep.ari_vs_true)
                shots_l.append(rep.total_shots)
                calls_l.append(res.total_qpu_calls)
                saved_l.append(rep.shots_saved_pct)
                times_l.append(elapsed)

            row = {
                "N": n,
                "Complete Pairs": total_pairs,
                "Method": label,
                "Coph Mean": round(float(np.mean(cophs)), 4),
                "MST W_Ratio Mean": round(float(np.mean(wrats)), 4),
                "ARI_True Mean": round(float(np.mean(aris_t)), 3),
                "QPU Calls Mean": int(round(float(np.mean(calls_l)))),
                "Shots Mean": int(round(float(np.mean(shots_l)))),
                "Shots Std": int(round(float(np.std(shots_l)))),
                "Saved Mean (%)": round(float(np.mean(saved_l)), 2),
                "Saved Std (%)": round(float(np.std(saved_l)), 2),
            }
            rows.append(row)
            print(
                f"  N={n:3d} (pairs={total_pairs:5d}) | {label:24s} | "
                f"Coph={row['Coph Mean']:.4f} | W_rat={row['MST W_Ratio Mean']:.4f} | ARI={row['ARI_True Mean']:.3f} | "
                f"Calls={row['QPU Calls Mean']:5d} | Shots={row['Shots Mean']:8d} ({row['Saved Mean (%)']:5.2f}%)"
            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "exp1b_n_scaling_crossover.csv"), index=False)
    return df


def run_exp2_swap_and_noise(results_dir: str) -> None:
    """Exp 2A-C: Standard vs Destructive SWAP transpilation, noisy Aer (5 seeds), bias & REM scaling."""
    print("\n=== Exp 2A: IBM-Basis Transpiled Gate Counts & Depth (Standard vs Destructive SWAP) ===")
    res_rows: List[Dict[str, object]] = []
    # Dense/realistic binary vectors across d=4..64 and truly sparse (s=4) across d=16..1024
    for regime, specs in [
        ("Dense/Clustered (SoftDep)", [(d, make_software_dependency_dataset(6, d, 2, seed=42)[0]) for d in [4, 8, 16, 32, 64]]),
        ("Truly Sparse (s=4 active)", [(d, _make_sparse_pair(d, 4)) for d in [16, 64, 256, 1024]]),
    ]:
        for d, X_sub in specs:
            for swap_type in ["standard", "destructive"]:
                for sparse_prep in [False, True]:
                    est = QuantumJaccardEstimator(
                        X_sub, mode="qiskit_aer", swap_type=swap_type, use_sparse_prep=sparse_prep, optimization_level=2, seed=42
                    )
                    st = est.circuit_resource_stats(0, 1)
                    res_rows.append({
                        "Regime": regime,
                        "Dim (d)": d,
                        "Swap Type": swap_type,
                        "Prep": "SparsePrefixTree" if sparse_prep else "DenseStatePrep",
                        "Qubits": st["qubits"],
                        "Depth": st["depth"],
                        "CX Count": st["cx_count"],
                        "1Q Gates": st["sq_gates"],
                    })
                    print(f"  {regime:26s} d={d:4d} | {swap_type:11s} + {('Sparse' if sparse_prep else 'Dense'):6s} | q={st['qubits']:2d} | depth={st['depth']:4d} | CX={st['cx_count']:4d}")
    pd.DataFrame(res_rows).to_csv(os.path.join(results_dir, "exp2a_transpilation_resources.csv"), index=False)

    print("\n=== Exp 2B: Noisy Qiskit Aer Comparison (Standard vs Destructive SWAP, 5 seeds, d=16) ===")
    X_n, y_n = make_chain_binary_clusters(
        n_samples=12, dim=16, n_clusters=3, active_bits=2, noise_prob=0.0, graded_weights=True, seed=21
    )
    cls_n = classical_single_linkage(X_n)
    noise_sym = make_nisq_noise_model(readout_err=0.035, p_1q=0.0005, p_2q=0.008)
    noise_asym = make_asymmetric_crosstalk_noise_model(ro_p01=0.020, ro_p10=0.050, p_1q=0.0006, p_2q=0.010, p_crosstalk_zz=0.004)
    seeds = [1, 2, 3, 4, 5]
    m_0, m_max, delta = 64, 2048, 0.05

    noisy_rows: List[Dict[str, object]] = []
    for n_label, n_model in [("Symmetric NISQ", noise_sym), ("Asym-Readout + ZZ-Crosstalk", noise_asym)]:
        configs = [
            ("Standard SWAP (Dense, 9q)", "standard", False, False, "pac"),
            ("Standard SWAP (Sparse, 9q)", "standard", True, False, "pac"),
            ("Destructive SWAP (Dense, 8q)", "destructive", False, False, "pac"),
            ("Destructive SWAP (Sparse, 8q)", "destructive", True, False, "pac"),
            ("Destructive SWAP (Sparse + REM, 8q)", "destructive", True, True, "pac"),
        ]
        for label, sw_t, sp_p, rem_flag, algo in configs:
            cophs, wrats, aris_c, aris_t, shots_l, saved_l = [], [], [], [], [], []
            st_rep = None
            for s in seeds:
                est = QuantumJaccardEstimator(
                    X_n, mode="qiskit_aer", swap_type=sw_t, noise_model=n_model,
                    use_rem=rem_flag, use_sparse_prep=sp_p, cal_shots=4096, optimization_level=2, seed=40 + s,
                )
                if st_rep is None:
                    st_rep = est.circuit_resource_stats(0, 1)
                res = hq_slink_exact_pac(est, m_0=m_0, m_max=m_max, delta=delta, refine_mst_edges="full")
                rep = evaluate_clustering(
                    X_n, res.linkage_matrix, cls_n.linkage_matrix,
                    res.mst_edges, cls_n.mst_edges, res.total_shots, m_max, y_n, 3,
                )
                cophs.append(rep.cophenetic_vs_classical)
                wrats.append(rep.mst_true_weight_ratio)
                aris_c.append(rep.ari_vs_classical)
                aris_t.append(rep.ari_vs_true)
                shots_l.append(rep.total_shots)
                saved_l.append(rep.shots_saved_pct)
            row = {
                "Noise Model": n_label,
                "Config": label,
                "Qubits": st_rep["qubits"],
                "Depth": st_rep["depth"],
                "CX": st_rep["cx_count"],
                "Coph Mean": round(float(np.mean(cophs)), 4),
                "Coph Std": round(float(np.std(cophs)), 4),
                "W_Ratio Mean": round(float(np.mean(wrats)), 4),
                "ARI_SLINK Mean": round(float(np.mean(aris_c)), 3),
                "ARI_True Mean": round(float(np.mean(aris_t)), 3),
                "Shots Mean": int(round(float(np.mean(shots_l)))),
                "Saved Mean (%)": round(float(np.mean(saved_l)), 2),
            }
            noisy_rows.append(row)
            print(
                f"  {n_label:27s} | {label:35s} | CX={row['CX']:2d} | "
                f"Coph={row['Coph Mean']:.4f}+/-{row['Coph Std']:.4f} | W_rat={row['W_Ratio Mean']:.4f} | "
                f"ARI_t={row['ARI_True Mean']:.3f} | Shots={row['Shots Mean']:6d}"
            )
    pd.DataFrame(noisy_rows).to_csv(os.path.join(results_dir, "exp2b_noisy_swap_aer.csv"), index=False)

    print("\n=== Exp 2C: Noise Isolation (Gate Bias vs Readout Bias) & REM Variance Scaling ===")
    # Pair with true p = 2/3 from Appendix A across 30 trials of 2048 shots
    from hq_slink import make_appendix_a_dataset
    X_a, _ = make_appendix_a_dataset()
    p_true = 2.0 / 3.0
    iso_rows = []
    for tag, nm, use_rem in [
        ("Ideal (No Noise)", None, False),
        ("Gate Noise Only (p1q=0.0006, p2q=0.01)", make_nisq_noise_model(0.0, 0.0006, 0.01), False),
        ("Asym Readout Only (p01=0.02, p10=0.05)", make_asymmetric_crosstalk_noise_model(0.02, 0.05, 0.0, 0.0, 0.0), False),
        ("Full Crosstalk Noise (No REM)", noise_asym, False),
        ("Full Crosstalk Noise (+ Tensored REM)", noise_asym, True),
    ]:
        p_hats = []
        for s in range(30):
            est = QuantumJaccardEstimator(
                X_a, mode="qiskit_aer", noise_model=nm, use_rem=use_rem, use_sparse_prep=True,
                fast_ideal_statevector=(nm is None), cal_shots=4096, optimization_level=2, seed=100 + s,
            )
            h, tot, sy, _ = est.sample_edges([(0, 1, 2048)])[0]
            p_hats.append((sy / tot) if use_rem else (2.0 * h / tot - 1.0))
        errs = np.array(p_hats) - p_true
        iso_rows.append({
            "Regime": tag,
            "Mean p_hat": round(float(np.mean(p_hats)), 4),
            "Signed Bias": round(float(np.mean(errs)), 4),
            "RMSE(p)": round(float(np.sqrt(np.mean(errs**2))), 4),
        })
        print(f"  {tag:40s} | mean_p={np.mean(p_hats):.4f} | bias={np.mean(errs):+.4f} | RMSE={np.sqrt(np.mean(errs**2)):.4f}")
    pd.DataFrame(iso_rows).to_csv(os.path.join(results_dir, "exp2c_noise_bias_isolation.csv"), index=False)


def _make_sparse_pair(d: int, s: int) -> np.ndarray:
    X = np.zeros((2, d), dtype=np.uint8)
    X[0, :s] = 1
    X[1, 1 : s + 1] = 1
    return X


def run_exp3_ablation_and_sensitivity(results_dir: str) -> pd.DataFrame:
    """Exp 3A (10-seed ablation on heterogeneous SoftDep) & Exp 3B (parameter sensitivity)."""
    print("\n=== Exp 3A: 10-Seed Ablation Study on Heterogeneous SoftDep (N=40, d=256, M_max=2048) ===")
    m_0, m_max, delta = 64, 2048, 0.05
    seeds = list(range(1, 11))

    configs = [
        ("V0: Classical MinHash+SLINK", None),
        ("V1: Vanilla Hoeffding+RR (nominal)", dict(bound_method="hoeffding", allocation_strategy="round_robin_doubling", clip_pmax=False, use_l1_pruning=False, use_domination_pruning=False, confidence_mode="nominal", orthogonal_cap_shots=None, refine_mst_edges="none")),
        ("V2: + p_max Clipping", dict(bound_method="hoeffding", allocation_strategy="round_robin_doubling", clip_pmax=True, use_l1_pruning=False, use_domination_pruning=False, confidence_mode="nominal", orthogonal_cap_shots=None, refine_mst_edges="none")),
        ("V3: + Clopper-Pearson Bound", dict(bound_method="clopper_pearson", allocation_strategy="round_robin_doubling", clip_pmax=True, use_l1_pruning=False, use_domination_pruning=False, confidence_mode="nominal", orthogonal_cap_shots=None, refine_mst_edges="none")),
        ("V4: + Anytime Union-Bound (SuccElim)", dict(bound_method="clopper_pearson", allocation_strategy="round_robin_doubling", clip_pmax=True, use_l1_pruning=False, use_domination_pruning=False, confidence_mode="union_bound_anytime", orthogonal_cap_shots=None, refine_mst_edges="none")),
        ("V5: + LUCB Allocation", dict(bound_method="clopper_pearson", allocation_strategy="lucb", clip_pmax=True, use_l1_pruning=False, use_domination_pruning=False, confidence_mode="union_bound_anytime", orthogonal_cap_shots=None, refine_mst_edges="none")),
        ("V6: + L1 & Domination (Exact-PAC)", dict(bound_method="clopper_pearson", allocation_strategy="lucb", clip_pmax=True, use_l1_pruning=True, use_domination_pruning=True, confidence_mode="union_bound_anytime", orthogonal_cap_shots=None, refine_mst_edges="order")),
        ("V7: + Safe OrthoCap (m_orth=128)", dict(bound_method="clopper_pearson", allocation_strategy="lucb", clip_pmax=True, use_l1_pruning=True, use_domination_pruning=True, confidence_mode="union_bound_anytime", orthogonal_cap_shots=128, refine_mst_edges="order")),
        ("V8: + MinHash Pre-Filter (Fast+MH)", dict(bound_method="clopper_pearson", allocation_strategy="lucb", clip_pmax=True, use_l1_pruning=True, use_domination_pruning=True, confidence_mode="union_bound_anytime", orthogonal_cap_shots=128, use_minhash_prefilter=True, refine_mst_edges="order")),
    ]

    rows: List[Dict[str, object]] = []
    for label, kwargs in configs:
        coph_l, tau_l, wrat_l, ari_l, saved_l, shots_l, calls_l = [], [], [], [], [], [], []
        for s in seeds:
            X, y = make_heterogeneous_software_dependency_dataset(n_modules=40, dim=256, n_subsystems=4, seed=50 + s)
            cls_res = classical_single_linkage(X)
            if kwargs is None:
                res = classical_minhash_slink(X, seed=100 + s)
            else:
                est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=100 + s)
                res = run_hq_slink(est, m_0=m_0, m_max=m_max, delta=delta, record_logs=False, **kwargs)
            rep = evaluate_clustering(
                X, res.linkage_matrix, cls_res.linkage_matrix,
                res.mst_edges, cls_res.mst_edges, res.total_shots, m_max, y, 4,
            )
            coph_l.append(rep.cophenetic_vs_classical)
            tau_l.append(rep.kendall_tau_vs_classical)
            wrat_l.append(rep.mst_true_weight_ratio)
            ari_l.append(rep.ari_vs_true)
            saved_l.append(rep.shots_saved_pct)
            shots_l.append(rep.total_shots)
            calls_l.append(res.total_qpu_calls)

        row = {
            "Variant": label,
            "Coph Mean": round(float(np.mean(coph_l)), 4),
            "Coph Std": round(float(np.std(coph_l)), 4),
            "Tau Mean": round(float(np.mean(tau_l)), 4),
            "W_Ratio Mean": round(float(np.mean(wrat_l)), 4),
            "ARI Mean": round(float(np.mean(ari_l)), 4),
            "Shots Mean": int(round(float(np.mean(shots_l)))),
            "Shots Std": int(round(float(np.std(shots_l)))),
            "Calls Mean": int(round(float(np.mean(calls_l)))),
            "Saved Mean (%)": round(float(np.mean(saved_l)), 2),
            "Saved Std (%)": round(float(np.std(saved_l)), 2),
        }
        rows.append(row)
        print(
            f"  {label:38s} | Coph={row['Coph Mean']:.4f}+/-{row['Coph Std']:.4f} | "
            f"Tau={row['Tau Mean']:.3f} | W_rat={row['W_Ratio Mean']:.4f} | ARI={row['ARI Mean']:.3f} | "
            f"Shots={row['Shots Mean']:7d} ({row['Saved Mean (%)']:5.2f}+/-{row['Saved Std (%)']:.2f}%)"
        )
    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(os.path.join(results_dir, "exp3a_ablation_study.csv"), index=False)

    print("\n=== Exp 3B: Hyperparameter Sensitivity (M_max, m_orth, K_mh) (5 seeds) ===")
    sens_rows: List[Dict[str, object]] = []
    s5 = [1, 2, 3, 4, 5]
    # 1. Sweep M_max for Exact-PAC & Fast+MinHash
    for m_cap in [512, 1024, 2048, 4096]:
        for mode_name, use_mh, m_o in [("Exact-PAC", False, None), ("Fast+MinHash", True, 128)]:
            cophs, wrats, saveds = [], [], []
            for s in s5:
                X, y = make_heterogeneous_software_dependency_dataset(n_modules=40, dim=256, n_subsystems=4, seed=50 + s)
                cls_res = classical_single_linkage(X)
                est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=100 + s)
                res = run_hq_slink(
                    est, m_0=64, m_max=m_cap, delta=0.05, bound_method="clopper_pearson",
                    allocation_strategy="lucb", clip_pmax=True, use_l1_pruning=True,
                    use_domination_pruning=True, confidence_mode="union_bound_anytime",
                    orthogonal_cap_shots=m_o, use_minhash_prefilter=use_mh, refine_mst_edges="order",
                )
                rep = evaluate_clustering(X, res.linkage_matrix, cls_res.linkage_matrix, res.mst_edges, cls_res.mst_edges, res.total_shots, m_cap, y, 4)
                cophs.append(rep.cophenetic_vs_classical)
                wrats.append(rep.mst_true_weight_ratio)
                saveds.append(rep.shots_saved_pct)
            sens_rows.append({"Param": "M_max", "Value": f"{mode_name} M_max={m_cap}", "Coph": round(float(np.mean(cophs)), 4), "W_Ratio": round(float(np.mean(wrats)), 4), "Saved (%)": round(float(np.mean(saveds)), 2)})
            print(f"  Sensitivity M_max={m_cap:4d} ({mode_name:12s}) | Coph={np.mean(cophs):.4f} | W_rat={np.mean(wrats):.4f} | Saved={np.mean(saveds):.2f}%")

    # 2. Sweep m_orth and K_mh
    for m_o in [64, 128, 256]:
        cophs, wrats, saveds = [], [], []
        for s in s5:
            X, y = make_heterogeneous_software_dependency_dataset(n_modules=40, dim=256, n_subsystems=4, seed=50 + s)
            cls_res = classical_single_linkage(X)
            est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=100 + s)
            res = run_hq_slink(
                est, m_0=64, m_max=2048, delta=0.05, bound_method="clopper_pearson",
                allocation_strategy="lucb", clip_pmax=True, use_l1_pruning=True,
                use_domination_pruning=True, confidence_mode="union_bound_anytime",
                orthogonal_cap_shots=m_o, use_minhash_prefilter=False, refine_mst_edges="order",
            )
            rep = evaluate_clustering(X, res.linkage_matrix, cls_res.linkage_matrix, res.mst_edges, cls_res.mst_edges, res.total_shots, 2048, y, 4)
            cophs.append(rep.cophenetic_vs_classical); wrats.append(rep.mst_true_weight_ratio); saveds.append(rep.shots_saved_pct)
        sens_rows.append({"Param": "m_orth", "Value": f"m_orth={m_o}", "Coph": round(float(np.mean(cophs)), 4), "W_Ratio": round(float(np.mean(wrats)), 4), "Saved (%)": round(float(np.mean(saveds)), 2)})
        print(f"  Sensitivity m_orth={m_o:3d} (no MinHash) | Coph={np.mean(cophs):.4f} | W_rat={np.mean(wrats):.4f} | Saved={np.mean(saveds):.2f}%")

    for k_mh in [32, 64, 128]:
        cophs, wrats, saveds = [], [], []
        for s in s5:
            X, y = make_heterogeneous_software_dependency_dataset(n_modules=40, dim=256, n_subsystems=4, seed=50 + s)
            cls_res = classical_single_linkage(X)
            est = QuantumJaccardEstimator(X, mode="analytic_shot", seed=100 + s)
            res = run_hq_slink(
                est, m_0=64, m_max=2048, delta=0.05, bound_method="clopper_pearson",
                allocation_strategy="lucb", clip_pmax=True, use_l1_pruning=True,
                use_domination_pruning=True, confidence_mode="union_bound_anytime",
                orthogonal_cap_shots=128, use_minhash_prefilter=True, minhash_n_hashes=k_mh, refine_mst_edges="order",
            )
            rep = evaluate_clustering(X, res.linkage_matrix, cls_res.linkage_matrix, res.mst_edges, cls_res.mst_edges, res.total_shots, 2048, y, 4)
            cophs.append(rep.cophenetic_vs_classical); wrats.append(rep.mst_true_weight_ratio); saveds.append(rep.shots_saved_pct)
        sens_rows.append({"Param": "K_mh", "Value": f"K_mh={k_mh}", "Coph": round(float(np.mean(cophs)), 4), "W_Ratio": round(float(np.mean(wrats)), 4), "Saved (%)": round(float(np.mean(saveds)), 2)})
        print(f"  Sensitivity K_mh={k_mh:3d} (+MinHash)    | Coph={np.mean(cophs):.4f} | W_rat={np.mean(wrats):.4f} | Saved={np.mean(saveds):.2f}%")

    pd.DataFrame(sens_rows).to_csv(os.path.join(results_dir, "exp3b_sensitivity.csv"), index=False)
    return df_ab


def plot_comprehensive_figures(
    df2_res: pd.DataFrame, df1b: pd.DataFrame, df3a: pd.DataFrame, results_dir: str
) -> None:
    """Create publication-ready 3-panel summary figure for the revised manuscript."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.85))

    # Panel A: Transpiled CNOT Count vs Dimension (Truly Sparse s=4)
    ax = axes[0]
    sub = df2_res[df2_res["Regime"] == "Truly Sparse (s=4 active)"]
    styles = [
        ("standard", "DenseStatePrep", "Std-SWAP (Dense)", "s--", "#d62728"),
        ("destructive", "DenseStatePrep", "Des-SWAP (Dense)", "o-", "#ff7f0e"),
        ("destructive", "SparsePrefixTree", "Des-SWAP (SparsePrefix)", "^-", "#2ca02c"),
    ]
    for sw, pr, lbl, fmt, col in styles:
        s_df = sub[(sub["Swap Type"] == sw) & (sub["Prep"] == pr)]
        ax.plot(s_df["Dim (d)"], s_df["CX Count"], fmt, color=col, linewidth=2.2, markersize=6, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([16, 64, 256, 1024])
    ax.set_xticklabels(["16\n(8/9q)", "64\n(12/13q)", "256\n(16/17q)", "1024\n(20/21q)"], fontsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xlabel("Dimension d (Qubits)", fontsize=11, fontweight="semibold")
    ax.set_ylabel("Transpiled CNOT Count (log)", fontsize=11, fontweight="semibold")
    ax.set_title("(a) IBM-Basis CNOT Scaling (s=4)", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.8, loc="upper left", framealpha=0.92)

    # Panel B: Dataset-Size N Scaling & O(N log N) Crossover
    ax = axes[1]
    for meth, col, fmt in [
        ("Uniform (N^2 * M_max)", "#7f7f7f", "s--"),
        ("SuccElim (UB)", "#ff7f0e", "o:"),
        ("HQ-SLINK+ Exact-PAC (UB)", "#1f77b4", "d-"),
        ("HQ-SLINK+ Fast+MinHash", "#2ca02c", "^-"),
    ]:
        s_df = df1b[df1b["Method"] == meth]
        ax.plot(s_df["N"], s_df["Shots Mean"], fmt, color=col, linewidth=2.2, markersize=6, label=meth)
    ax.set_yscale("log")
    ax.tick_params(axis="both", labelsize=10)
    ax.set_xlabel("Dataset Size N (d=256)", fontsize=11, fontweight="semibold")
    ax.set_ylabel("Mean QPU Shots (log)", fontsize=11, fontweight="semibold")
    ax.set_title("(b) N-Scaling & Orthogonal Barrier", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.8, loc="lower right", framealpha=0.92)

    # Panel C: 10-Seed Ablation Progression (V1..V8)
    ax = axes[2]
    df_q = df3a[df3a["Variant"] != "V0: Classical MinHash+SLINK"].reset_index(drop=True)
    x_pos = np.arange(len(df_q))
    ax.bar(
        x_pos, df_q["Saved Mean (%)"], yerr=df_q["Saved Std (%)"],
        capsize=3, color="#2b7bba", alpha=0.85, label="Shots Saved (%)",
    )
    ax.set_ylabel("Shots Saved vs. Uniform (%)", fontsize=11, fontweight="semibold")
    ax.set_ylim(0, 108)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"V{i}" for i in range(1, len(df_q) + 1)], fontsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xlabel("Ablation Step (V1..V8)", fontsize=11, fontweight="semibold")
    ax.set_title("(c) 10-Seed Ablation & Fidelity", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(x_pos, df_q["Coph Mean"], "D-", color="#d62728", linewidth=2.2, markersize=5.5, label="Coph (vs SLINK)")
    ax2.set_ylabel("Cophenetic Corr. vs. SLINK", fontsize=11, fontweight="semibold")
    ax2.set_ylim(0.85, 1.015)
    ax2.tick_params(axis="y", labelsize=10)

    lines1, lbls1 = ax.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbls1 + lbls2, loc="center left", bbox_to_anchor=(0.02, 0.58), fontsize=8.8, framealpha=0.95)

    plt.tight_layout(w_pad=1.6, pad=0.6)
    out_png = os.path.join(results_dir, "hq_slink_benchmarks.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"\nSaved comprehensive 3-panel plot to: {out_png}")


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root, "results")
    os.makedirs(results_dir, exist_ok=True)

    df1b = run_exp1b_n_scaling_crossover(results_dir)
    run_exp2_swap_and_noise(results_dir)
    df2_res = pd.read_csv(os.path.join(results_dir, "exp2a_transpilation_resources.csv"))
    df3a = run_exp3_ablation_and_sensitivity(results_dir)
    plot_comprehensive_figures(df2_res, df1b, df3a, results_dir)
    run_exp1a_dimension_scaling_aer(results_dir)
    print("\nALL COMPREHENSIVE BENCHMARKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
