# HQ-SLINK+: Hybrid Quantum-Classical Single Linkage Clustering

Full Qiskit 2.6.2 + Qiskit Aer 0.18.4 implementation and experimental reproducibility artifact for **HQ-SLINK+** (*Hybrid Quantum-Classical Single Linkage Clustering with Adaptive Shot Allocation and Jaccard Overlap Estimation*).

## Core Capabilities

1. **Shallow Destructive SWAP & Sparse Prefix-Tree State Preparation** (`hq_slink/quantum_jaccard.py`):
   - Replaces standard $(2n+1)$-qubit Fredkin SWAP tests with a constant Bell-depth ($2n$-qubit, $n$ parallel CNOT + Hadamard) destructive SWAP estimator.
   - Sparse prefix-tree state synthesis below the empirical CNOT crossover ($s \le O(2^{n/2})$) reduces 20-qubit ($d=1024$) IBM-basis transpiled CNOT counts from 1,473 (dense standard SWAP) and 1,413 (dense destructive SWAP) down to 26 for four-hot sparse vectors, while automatically falling back to dense preparation for denser vectors (`500 CX` vs `548 CX` standard on 20 Newsgroups).
   - Includes $O(n)$-per-shot local Bell tensorized Readout Error Mitigation (REM).
2. **Exact Finite-Sample Bounds & $p_{\max}$ Clipping** (`hq_slink/bounds.py`):
   - Algebraic overlap upper ceiling $p_{ij}^{\max} = \min(w_i, w_j) / \max(w_i, w_j)$.
   - Anytime union-bound Clopper-Pearson intervals (ideal/unweighted shots) and union-bound Empirical Bernstein/Hoeffding intervals (REM-weighted shots).
3. **Adaptive Prim MST Control & MinHash Acceleration** (`hq_slink/clustering.py`):
   - **`Exact-PAC` (`hq_slink_exact_pac`):** Zero-shot $L_1$ lower-bound pruning, per-vertex domination pruning (Lemma 1), LUCB best-pair sampling, and post-MST refinement (`order` / `full`).
   - **`Fast+MinHash` (`hq_slink_improved`):** Prepends a connected sub-quadratic LSH-banded MinHash candidate graph ($K_{\mathrm{mh}}=64$, avoiding $O(N^2 K_{\mathrm{mh}})$ similarity tensors) with safe orthogonal early stopping to bypass the orthogonal-cut barrier.

## Repository Structure

- `hq_slink/bounds.py` — Jaccard reconstruction, sensitivity bounds, Hoeffding, Clopper-Pearson, Empirical Bernstein, and $L_1$ pruning bounds.
- `hq_slink/quantum_jaccard.py` — Destructive SWAP & Standard SWAP circuits, sparse prefix-tree state preparation, IBM transpilation benchmarks, Qiskit Aer execution, NISQ noise models, and tensored REM.
- `hq_slink/clustering.py` — Classical Exact SLINK, Classical MinHash+SLINK, Uniform-Shot, Vanilla Hoeffding+RR (`hq_slink_paper`), Anytime `SuccElim (UB)`, Strict `Exact-PAC` (`hq_slink_exact_pac`), and `Fast+MinHash` (`hq_slink_improved`).
- `hq_slink/datasets.py` — Synthetic tie-broken chain generators, software dependency benchmarks, and real dataset loaders (`UCI Zoo`, `Sklearn AST`, `UCI Digits`, `20 Newsgroups`).
- `hq_slink/metrics.py` — Cophenetic correlation, Kendall's $\tau$, Adjusted Rand Index (`ARI`), V-measure, Silhouette, MST weight distortion ratio $\rho_{\mathrm{MST}}$, and shot savings.
- `scripts/verify_appendix_a.py` — 20-seed $N=4, d=4$ unbiasedness and estimation verification.
- `scripts/run_benchmarks.py` — Exp. 1A/1B (scaling & crossover), Exp. 2 (circuit transpilation, noisy Aer & REM), Exp. 3 (ablation), and Figure 1 generation (`results/hq_slink_benchmarks.png`).
- `scripts/run_real_datasets.py` — Exp. 4 evaluation on `UCI Zoo`, `Sklearn AST`, `UCI Digits`, and `20 Newsgroups`.
- `scripts/run_literature_comparison.py` — Exp. 5 evaluation on thermometer-encoded `Iris`, `Wine`, and `Wisconsin Breast Cancer`.
- `tests/test_hq_slink.py` — Unit tests covering math bounds, circuits, REM, and clustering correctness.
- `tests/test_audit_checks.py` — Verification tests for Monte Carlo coverage (unweighted & REM), anytime inspection count $R$, exhaustive small-$N$ exact MST recovery, sub-quadratic LSH scaling, and sparse-vs-dense CNOT crossover.
- `results/` — Saved CSV tables and summary figure from all benchmark runs.

## Quick Start & Reproducibility

```bash
python -m venv .venv
# Activate .venv, then install tested dependencies:
pip install -r requirements.txt

# Run unit & verification tests (12 tests total):
python tests/test_hq_slink.py
python tests/test_audit_checks.py

# Run supplementary 20-seed unbiasedness check:
python scripts/verify_appendix_a.py

# Reproduce full Qiskit Aer benchmarks & figures:
python scripts/run_benchmarks.py
python scripts/run_real_datasets.py
python scripts/run_literature_comparison.py
```
