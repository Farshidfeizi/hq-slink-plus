"""Synthetic and realistic sparse binary benchmark datasets for HQ-SLINK."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def make_appendix_a_dataset() -> Tuple[np.ndarray, np.ndarray]:
    """Exact N=4, d=4 binary dataset from Appendix A of the paper."""
    X = np.array(
        [
            [1, 1, 0, 0],  # x_1
            [1, 1, 1, 0],  # x_2
            [0, 0, 1, 1],  # x_3
            [0, 0, 0, 1],  # x_4
        ],
        dtype=np.uint8,
    )
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    return X, y


def make_chain_binary_clusters(
    n_samples: int = 24,
    dim: int = 64,
    n_clusters: int = 3,
    active_bits: int | None = None,
    step_flip: int = 1,
    noise_prob: float = 0.01,
    graded_weights: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate non-convex chain-like binary clusters in {0, 1}^d.

    Each cluster traces a chain in binary feature space by shifting an active
    feature window across a cluster-specific subspace, producing elongated
    non-convex manifolds where Single Linkage excels over centroid methods.
    When `graded_weights=True`, window lengths vary mildly along each chain to
    break exact distance ties and yield a unique canonical MST.
    """
    rng = np.random.default_rng(seed)
    subspace_size = max(2, dim // n_clusters)
    if active_bits is None:
        active_bits = max(2, subspace_size // 3)
    active_bits = min(active_bits, max(1, subspace_size - 1))

    X_list = []
    y_list = []
    per_cluster = [n_samples // n_clusters + (1 if i < n_samples % n_clusters else 0) for i in range(n_clusters)]

    for c_idx, count in enumerate(per_cluster):
        base = c_idx * subspace_size
        perm = rng.permutation(min(subspace_size, dim - base)) + base
        perm = perm[perm < dim]
        L = len(perm)
        w = min(active_bits, max(2, L // 2))
        pos = 0
        for t in range(count):
            vec = np.zeros(dim, dtype=np.uint8)
            if graded_weights:
                # Vary active window width slightly along chain + advance by 1 bit per hop to break ties
                w_t = min(L - 1, max(2, w + (t % 3) - 1))
                start = pos % max(1, L - w_t + 1)
                idx = perm[start : start + w_t]
                pos += 1
            else:
                start = (t * step_flip) % max(1, L - w + 1)
                idx = perm[start : start + w]
            vec[idx] = 1
            if noise_prob > 0.0:
                flips = rng.random(dim) < noise_prob
                vec ^= flips.astype(np.uint8)
            if vec.sum() == 0:
                vec[perm[0]] = 1
            X_list.append(vec)
            y_list.append(c_idx)

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int64)
    order = rng.permutation(len(y))
    return X[order], y[order]


def make_heterogeneous_software_dependency_dataset(
    n_modules: int = 40,
    dim: int = 256,
    n_subsystems: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate software modules with heterogeneous fan-out (varying L1 norms) across subsystems.

    Modules share a core subsystem API plus module-specific helper dependencies of varying
    breadth, producing realistic unequal L1 norms where p_max clipping and zero-shot L1
    pruning activate strongly alongside intra-subsystem chaining.
    """
    rng = np.random.default_rng(seed)
    block_size = max(4, dim // n_subsystems)
    X = np.zeros((n_modules, dim), dtype=np.uint8)
    y = np.zeros(n_modules, dtype=np.int64)

    for i in range(n_modules):
        c = i % n_subsystems
        y[i] = c
        lo = c * block_size
        hi = dim if c == n_subsystems - 1 else min(dim, (c + 1) * block_size)
        # Heterogeneous intra-subsystem density across modules (0.35 to 0.85)
        tier = (i // n_subsystems) % 4
        intra_p = [0.85, 0.65, 0.45, 0.30][tier]
        sub_bits = rng.random(hi - lo) < intra_p
        X[i, lo:hi] = sub_bits.astype(np.uint8)
        # Sparse cross-subsystem leakage
        bg_bits = rng.random(dim) < 0.015
        X[i] |= bg_bits.astype(np.uint8)
        if X[i].sum() < 2:
            X[i, lo : lo + 2] = 1

    order = rng.permutation(n_modules)
    return X[order], y[order]


def make_software_dependency_dataset(
    n_modules: int = 24,
    dim: int = 64,
    n_subsystems: int = 3,
    intra_density: float = 0.70,
    inter_density: float = 0.03,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate a software module dependency matrix (Section 1 & 5.1).

    Modules in the same subsystem share strong dependency signatures with a
    chain/hierarchical structure, while cross-subsystem dependencies are sparse.
    """
    rng = np.random.default_rng(seed)
    block_size = max(2, dim // n_subsystems)
    X = np.zeros((n_modules, dim), dtype=np.uint8)
    y = np.zeros(n_modules, dtype=np.int64)

    for i in range(n_modules):
        c = i % n_subsystems
        y[i] = c
        lo = c * block_size
        hi = dim if c == n_subsystems - 1 else min(dim, (c + 1) * block_size)
        # Background sparse dependencies
        X[i] = (rng.random(dim) < inter_density).astype(np.uint8)
        # Strong subsystem dependencies
        X[i, lo:hi] = (rng.random(hi - lo) < intra_density).astype(np.uint8)
        if X[i].sum() == 0:
            X[i, lo] = 1

    order = rng.permutation(n_modules)
    return X[order], y[order]


def make_molecular_fingerprint_dataset(
    n_molecules: int = 24,
    dim: int = 256,
    n_scaffolds: int = 4,
    scaffold_bits: int = 12,
    substituent_bits: int = 6,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate sparse binary molecular fingerprints (e.g., ECFP-like bit vectors)."""
    rng = np.random.default_rng(seed)
    scaffolds = []
    for _ in range(n_scaffolds):
        bits = rng.choice(dim, size=scaffold_bits, replace=False)
        scaffolds.append(bits)

    X = np.zeros((n_molecules, dim), dtype=np.uint8)
    y = np.zeros(n_molecules, dtype=np.int64)
    for i in range(n_molecules):
        c = i % n_scaffolds
        y[i] = c
        # Keep most of the scaffold bits
        keep = rng.random(scaffold_bits) < 0.85
        if not np.any(keep):
            keep[0] = True
        X[i, scaffolds[c][keep]] = 1
        # Add molecule-specific substituent bits
        sub = rng.choice(dim, size=substituent_bits, replace=False)
        X[i, sub] = 1

    order = rng.permutation(n_molecules)
    return X[order], y[order]


def load_real_uci_digits(
    n_per_class: int = 10,
    classes: Tuple[int, ...] = (0, 1, 4),
    threshold: float = 6.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and binarize UCI Digits (d=64, 12 qubits) from scikit-learn."""
    from sklearn.datasets import load_digits

    dig = load_digits()
    rng = np.random.default_rng(seed)
    indices = []
    for c in classes:
        cls_idx = np.where(dig.target == c)[0]
        indices.append(rng.choice(cls_idx, size=min(n_per_class, len(cls_idx)), replace=False))
    sel = np.concatenate(indices)
    X = (dig.data[sel] >= threshold).astype(np.uint8)
    y_raw = dig.target[sel]
    y = np.array([classes.index(int(v)) for v in y_raw], dtype=np.int64)
    # Ensure non-zero vectors
    for i in range(len(X)):
        if X[i].sum() == 0:
            X[i, int(np.argmax(dig.data[sel[i]]))] = 1
    order = rng.permutation(len(y))
    return X[order], y[order]


def load_real_20newsgroups(
    n_per_class: int = 10,
    dim: int = 256,
    categories: Tuple[str, ...] = ("sci.space", "rec.sport.baseball", "comp.graphics"),
    min_active_bits: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and binarize 20 Newsgroups text documents (d=256, 16 qubits) via corpus BoW."""
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer

    ng = fetch_20newsgroups(subset="train", categories=list(categories))
    vec = CountVectorizer(binary=True, stop_words="english", max_features=dim)
    X_all = vec.fit_transform(ng.data).toarray().astype(np.uint8)

    rng = np.random.default_rng(seed)
    indices = []
    for c in range(len(categories)):
        cls_idx = [i for i in np.where(ng.target == c)[0] if X_all[i].sum() >= min_active_bits]
        indices.append(rng.choice(cls_idx, size=min(n_per_class, len(cls_idx)), replace=False))
    sel = np.concatenate(indices)
    X = X_all[sel]
    y = ng.target[sel].astype(np.int64)
    order = rng.permutation(len(y))
    return X[order], y[order]


def load_real_sklearn_dependencies(
    packages: Tuple[str, ...] = ("cluster", "tree", "metrics", "decomposition"),
    max_per_pkg: int = 8,
    dim: int = 64,
    min_deps: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a real Python software module dependency matrix from scikit-learn via AST."""
    import ast
    import os
    from collections import Counter

    import sklearn

    base = os.path.dirname(sklearn.__file__)
    labels: list[int] = []
    deps_list: list[set[str]] = []

    for c_idx, pkg in enumerate(packages):
        pdir = os.path.join(base, pkg)
        if not os.path.isdir(pdir):
            continue
        files = sorted(
            f for f in os.listdir(pdir) if f.endswith(".py") and not f.startswith("test_") and f != "__init__.py"
        )[:max_per_pkg]
        for fn in files:
            path = os.path.join(pdir, fn)
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                tree = ast.parse(fh.read())
            refs: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    refs.add(".".join(parts[: min(3, len(parts))]))
                    for al in node.names:
                        refs.add(al.name)
                elif isinstance(node, ast.Import):
                    for al in node.names:
                        refs.add(al.name)
            if len(refs) >= min_deps:
                labels.append(c_idx)
                deps_list.append(refs)

    cnt = Counter(tok for s in deps_list for tok in s)
    vocab = [tok for tok, _ in cnt.most_common(dim)]
    vmap = {tok: idx for idx, tok in enumerate(vocab)}
    X = np.zeros((len(deps_list), dim), dtype=np.uint8)
    for i, s in enumerate(deps_list):
        for tok in s:
            if tok in vmap:
                X[i, vmap[tok]] = 1
    keep = X.sum(axis=1) > 0
    return X[keep], np.array(labels, dtype=np.int64)[keep]


def load_real_uci_zoo(
    n_per_class: int = 8,
    classes: Tuple[str, ...] = ("mammal", "bird", "fish", "insect"),
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and one-hot/binary encode UCI Zoo biological traits from OpenML."""
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import OneHotEncoder

    zoo = fetch_openml("zoo", version=1, as_frame=True, parser="auto")
    df_z = zoo.data
    y_all = zoo.target.to_numpy()
    enc = OneHotEncoder(sparse_output=False)
    X_all = enc.fit_transform(df_z).astype(np.uint8)

    rng = np.random.default_rng(seed)
    indices = []
    for c in classes:
        cls_idx = np.where(y_all == c)[0]
        indices.append(rng.choice(cls_idx, size=min(n_per_class, len(cls_idx)), replace=False))
    sel = np.concatenate(indices)
    X = X_all[sel]
    y = np.array([classes.index(str(v)) for v in y_all[sel]], dtype=np.int64)
    order = rng.permutation(len(y))
    return X[order], y[order]
