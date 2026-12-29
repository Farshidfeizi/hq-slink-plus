"""Classical SLINK, Uniform-Shot baseline, Paper HQ-SLINK, and Improved HQ-SLINK+."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from .bounds import (
    BoundMethod,
    compute_jaccard_bounds,
    exact_jaccard_distance,
    l1_jaccard_lower_bound,
)
from .quantum_jaccard import QuantumJaccardEstimator

AllocationStrategy = Literal["round_robin_doubling", "lucb"]


@dataclass
class EdgeState:
    """Tracks accumulated quantum shot statistics and confidence interval for edge (u, v)."""

    u: int  # vertex in V_tree
    v: int  # vertex in V_rem
    w_u: float
    w_v: float
    even_hits: int = 0
    shots: int = 0
    sum_y: float = 0.0
    sum_y2: float = 0.0
    p_hat: float = 0.0
    d_hat: float = 0.5
    L: float = 0.0
    U: float = 1.0
    round_history: List[Tuple[int, float, float, float, float]] = field(default_factory=list)


@dataclass
class ClusteringResult:
    """Full output of a Single Linkage / MST clustering run."""

    mst_edges: List[Tuple[int, int, float]]
    linkage_matrix: np.ndarray
    total_shots: int
    total_qpu_calls: int
    edge_shots_map: Dict[Tuple[int, int], int]
    step_logs: List[Dict[str, object]] = field(default_factory=list)


def mst_to_linkage_matrix(mst_edges: List[Tuple[int, int, float]], n_samples: int) -> np.ndarray:
    """Convert N-1 MST edges into a scipy-compatible hierarchical linkage matrix Z."""
    sorted_edges = sorted(mst_edges, key=lambda e: (e[2], min(e[0], e[1]), max(e[0], e[1])))
    parent = list(range(n_samples))
    cluster_id = list(range(n_samples))
    cluster_size = [1] * n_samples

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    Z = np.zeros((n_samples - 1, 4), dtype=np.float64)
    for k, (u, v, dist) in enumerate(sorted_edges):
        ru, rv = find(u), find(v)
        if ru == rv:
            raise ValueError(f"Cycle detected in MST edges at step {k}: ({u}, {v})")
        cid_u, cid_v = cluster_id[ru], cluster_id[rv]
        if cid_u > cid_v:
            cid_u, cid_v = cid_v, cid_u
        new_size = cluster_size[ru] + cluster_size[rv]
        Z[k, 0] = cid_u
        Z[k, 1] = cid_v
        Z[k, 2] = max(0.0, float(dist))
        Z[k, 3] = float(new_size)

        # Union
        if cluster_size[ru] < cluster_size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        cluster_size[ru] = new_size
        cluster_id[ru] = n_samples + k

    return Z


def classical_single_linkage(X: np.ndarray, start_node: int = 0) -> ClusteringResult:
    """Exact classical Prim MST Single Linkage clustering (ground truth)."""
    X_arr = np.asarray(X, dtype=np.uint8)
    n = X_arr.shape[0]
    if n < 2:
        raise ValueError("Dataset must contain at least 2 samples.")

    in_tree = np.zeros(n, dtype=bool)
    in_tree[start_node] = True
    min_dist = np.array([exact_jaccard_distance(X_arr[start_node], X_arr[j]) for j in range(n)], dtype=np.float64)
    min_parent = np.full(n, start_node, dtype=np.int64)

    mst_edges: List[Tuple[int, int, float]] = []
    for _ in range(n - 1):
        best_v = -1
        best_d = float("inf")
        for v in range(n):
            if not in_tree[v] and min_dist[v] < best_d:
                best_d = min_dist[v]
                best_v = v
        u = int(min_parent[best_v])
        mst_edges.append((u, best_v, float(best_d)))
        in_tree[best_v] = True
        for v in range(n):
            if not in_tree[v]:
                d = exact_jaccard_distance(X_arr[best_v], X_arr[v])
                if d < min_dist[v]:
                    min_dist[v] = d
                    min_parent[v] = best_v

    Z = mst_to_linkage_matrix(mst_edges, n)
    return ClusteringResult(
        mst_edges=mst_edges,
        linkage_matrix=Z,
        total_shots=0,
        total_qpu_calls=0,
        edge_shots_map={},
    )


def uniform_shots_slink(
    estimator: QuantumJaccardEstimator,
    m_max: int = 512,
    start_node: int = 0,
    clip_pmax: bool = True,
) -> ClusteringResult:
    """Hybrid baseline without adaptive pruning: evaluates all N(N-1)/2 pairs at M_max shots."""
    n = estimator.n_samples
    pairs = [(i, j, m_max) for i in range(n) for j in range(i + 1, n)]
    samples = estimator.sample_edges(pairs)

    dist_mat = np.zeros((n, n), dtype=np.float64)
    edge_shots_map: Dict[Tuple[int, int], int] = {}
    total_shots = 0

    for (i, j, shots), (hits, tot, sy, sy2) in zip(pairs, samples):
        _, d_hat, _, _ = compute_jaccard_bounds(
            even_hits=hits,
            shots=tot,
            w_i=estimator.l1_norms[i],
            w_j=estimator.l1_norms[j],
            delta=0.05,
            method="empirical_bernstein" if estimator.use_rem else "hoeffding",
            clip_pmax=clip_pmax,
            sum_y=sy if estimator.use_rem else None,
            sum_y2=sy2 if estimator.use_rem else None,
            abs_bound=estimator.abs_bound,
        )
        dist_mat[i, j] = dist_mat[j, i] = d_hat
        edge_shots_map[(i, j)] = tot
        total_shots += tot

    # Prim on estimated distances
    in_tree = np.zeros(n, dtype=bool)
    in_tree[start_node] = True
    min_dist = dist_mat[start_node].copy()
    min_parent = np.full(n, start_node, dtype=np.int64)
    mst_edges: List[Tuple[int, int, float]] = []

    for _ in range(n - 1):
        best_v = -1
        best_d = float("inf")
        for v in range(n):
            if not in_tree[v] and min_dist[v] < best_d:
                best_d = min_dist[v]
                best_v = v
        u = int(min_parent[best_v])
        mst_edges.append((u, best_v, float(best_d)))
        in_tree[best_v] = True
        for v in range(n):
            if not in_tree[v] and dist_mat[best_v, v] < min_dist[v]:
                min_dist[v] = dist_mat[best_v, v]
                min_parent[v] = best_v

    Z = mst_to_linkage_matrix(mst_edges, n)
    return ClusteringResult(
        mst_edges=mst_edges,
        linkage_matrix=Z,
        total_shots=total_shots,
        total_qpu_calls=len(pairs),
        edge_shots_map=edge_shots_map,
    )


def _update_edge_from_sample(
    edge: EdgeState,
    sample: Tuple[int, int, float, float],
    delta_eff: float,
    bound_method: BoundMethod,
    clip_pmax: bool,
    use_weighted_stats: bool,
    abs_bound: float,
) -> None:
    hits, tot, sy, sy2 = sample
    edge.even_hits += hits
    edge.shots += tot
    edge.sum_y += sy
    edge.sum_y2 += sy2

    p_hat, d_hat, L_j, U_j = compute_jaccard_bounds(
        even_hits=edge.even_hits,
        shots=edge.shots,
        w_i=edge.w_u,
        w_j=edge.w_v,
        delta=delta_eff,
        method=bound_method,
        clip_pmax=clip_pmax,
        sum_y=edge.sum_y if use_weighted_stats else None,
        sum_y2=edge.sum_y2 if use_weighted_stats else None,
        abs_bound=abs_bound,
    )
    edge.p_hat = p_hat
    edge.d_hat = d_hat
    edge.L = L_j
    edge.U = U_j
    edge.round_history.append((edge.shots, p_hat, d_hat, L_j, U_j))


def _compute_minhash_signatures(
    X_arr: np.ndarray,
    n_hashes: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Compute MinHash signatures in O(N * nnz * n_hashes) time without N x N matrices."""
    n, _ = X_arr.shape
    rng = np.random.default_rng(seed)
    prime = (1 << 31) - 1
    a = rng.integers(1, prime - 1, size=n_hashes, dtype=np.int64)
    b = rng.integers(0, prime - 1, size=n_hashes, dtype=np.int64)

    sigs = np.full((n, n_hashes), prime, dtype=np.int64)
    for i in range(n):
        idx = np.flatnonzero(X_arr[i]).astype(np.int64)
        if len(idx) > 0:
            hashed = (idx[:, None] * a[None, :] + b[None, :]) % prime
            sigs[i] = hashed.min(axis=0)
    return sigs


def _lsh_candidate_neighbors(
    sigs: np.ndarray,
    top_k: int,
    seed: int = 42,
) -> Tuple[List[set[int]], Dict[Tuple[int, int], float]]:
    """Generate top-k sparse MinHash neighbor graph via sub-quadratic LSH banding.

    Uses r=2 LSH bands plus single-row fallback buckets if needed to avoid any O(N^2 * K)
    all-pairs broadcasting tensor while bounding per-bucket pair work.
    """
    n, n_hashes = sigs.shape
    rng = np.random.default_rng(seed + 997)
    cand_pairs: List[set[int]] = [set() for _ in range(n)]

    def _collect_from_bands(band_width: int, max_bucket_fanout: int) -> None:
        if band_width <= 0 or n_hashes < band_width:
            return
        n_bands = n_hashes // band_width
        for b_idx in range(n_bands):
            cols = slice(b_idx * band_width, (b_idx + 1) * band_width)
            buckets: Dict[Tuple[int, ...], List[int]] = {}
            for i in range(n):
                key = tuple(int(v) for v in sigs[i, cols])
                buckets.setdefault(key, []).append(i)
            for members in buckets.values():
                if len(members) <= 1:
                    continue
                if len(members) <= max_bucket_fanout:
                    for idx_a in range(len(members)):
                        u = members[idx_a]
                        for idx_b in range(idx_a + 1, len(members)):
                            v = members[idx_b]
                            cand_pairs[u].add(v)
                            cand_pairs[v].add(u)
                else:
                    # Cap fanout on oversized buckets (e.g., identical/zero rows) in O(|bucket| * f)
                    stride = max(1, len(members) // max_bucket_fanout)
                    for idx_a, u in enumerate(members):
                        for offset in range(1, min(len(members), max_bucket_fanout + 1)):
                            v = members[(idx_a + offset * stride) % len(members)]
                            if u != v:
                                cand_pairs[u].add(v)
                                cand_pairs[v].add(u)

    max_fanout = max(16, 4 * top_k)
    _collect_from_bands(band_width=2, max_bucket_fanout=max_fanout)

    # For vertices with too few candidates (< top_k), probe single-row bands (band_width=1)
    underfilled = {i for i in range(n) if len(cand_pairs[i]) < top_k}
    if underfilled and n_hashes >= 1:
        sample_rows = list(range(min(n_hashes, 16)))
        for r_idx in sample_rows:
            buckets1: Dict[int, List[int]] = {}
            for i in range(n):
                buckets1.setdefault(int(sigs[i, r_idx]), []).append(i)
            for members in buckets1.values():
                if len(members) <= 1:
                    continue
                sample_peers = members if len(members) <= max_fanout else list(
                    rng.choice(members, size=max_fanout, replace=False)
                )
                for u in members:
                    if u not in underfilled:
                        continue
                    for v in sample_peers:
                        if u != int(v):
                            cand_pairs[u].add(int(v))
                            cand_pairs[int(v)].add(u)

    # Score ONLY collided candidate edges in O(sum_i |cand_i| * K_mh)
    adj: List[set[int]] = [set() for _ in range(n)]
    sim_cache: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        peers = list(cand_pairs[i])
        if not peers:
            continue
        scored = []
        for j in peers:
            key = (i, j) if i < j else (j, i)
            s_val = sim_cache.get(key)
            if s_val is None:
                s_val = float(np.mean(sigs[i] == sigs[j]))
                sim_cache[key] = s_val
            scored.append((s_val, j))
        scored.sort(key=lambda x: (-x[0], x[1]))
        for _, j in scored[:top_k]:
            adj[i].add(j)
            adj[j].add(i)

    # Ensure graph connectivity by linking disconnected components in O(N) without N x N matrix
    visited = [False] * n
    components: List[List[int]] = []
    for i in range(n):
        if not visited[i]:
            comp = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            components.append(comp)

    if len(components) > 1:
        for c_idx in range(len(components) - 1):
            c1, c2 = components[c_idx], components[c_idx + 1]
            s1 = c1[: min(8, len(c1))]
            s2 = c2[: min(8, len(c2))]
            best_sim = -1.0
            best_pair = (c1[0], c2[0])
            for u in s1:
                for v in s2:
                    s_val = float(np.mean(sigs[u] == sigs[v]))
                    if s_val > best_sim:
                        best_sim = s_val
                        best_pair = (u, v)
            u, v = best_pair
            key = (u, v) if u < v else (v, u)
            sim_cache[key] = best_sim
            adj[u].add(v)
            adj[v].add(u)

    return adj, sim_cache


def minhash_candidate_graph(
    X: np.ndarray,
    top_k: int = 12,
    n_hashes: int = 64,
    seed: int = 42,
) -> List[set[int]]:
    """Build a connected O(N * top_k) sparse candidate adjacency list via sub-quadratic LSH MinHash.

    Computes MinHash signatures in O(N * nnz * n_hashes) time and collects candidate pairs via
    LSH banding without allocating an O(N^2 * n_hashes) or O(N^2) pairwise similarity tensor.
    """
    X_arr = np.asarray(X, dtype=np.uint8)
    n, _ = X_arr.shape
    if top_k >= n - 1:
        return [{j for j in range(n) if j != i} for i in range(n)]

    sigs = _compute_minhash_signatures(X_arr, n_hashes=n_hashes, seed=seed)
    adj, _ = _lsh_candidate_neighbors(sigs, top_k=top_k, seed=seed)
    return adj


def classical_minhash_slink(
    X: np.ndarray,
    top_k: Optional[int] = None,
    n_hashes: int = 64,
    seed: int = 42,
    start_node: int = 0,
) -> ClusteringResult:
    """Pure classical MinHash-estimated Single Linkage (sub-quadratic LSH candidate graph)."""
    X_arr = np.asarray(X, dtype=np.uint8)
    n, _ = X_arr.shape
    k_mh = top_k if top_k is not None else max(8, int(math.ceil(3.0 * math.log2(max(2, n)))))
    sigs = _compute_minhash_signatures(X_arr, n_hashes=n_hashes, seed=seed)
    if k_mh >= n - 1:
        adj = [{j for j in range(n) if j != i} for i in range(n)]
        sim_cache: Dict[Tuple[int, int], float] = {}
    else:
        adj, sim_cache = _lsh_candidate_neighbors(sigs, top_k=k_mh, seed=seed)

    def _mh_dist(u: int, v: int) -> float:
        key = (u, v) if u < v else (v, u)
        s_val = sim_cache.get(key)
        if s_val is None:
            s_val = float(np.mean(sigs[u] == sigs[v]))
            sim_cache[key] = s_val
        return 1.0 - max(0.0, s_val)

    # Run Prim on MinHash-estimated distances restricted to connected candidate graph `adj`
    in_tree = np.zeros(n, dtype=bool)
    in_tree[start_node] = True
    mst_edges: List[Tuple[int, int, float]] = []

    for _ in range(n - 1):
        best_e = None
        best_d = float("inf")
        for u in np.where(in_tree)[0]:
            ui = int(u)
            for v in adj[ui]:
                if not in_tree[v]:
                    d_mh = _mh_dist(ui, v)
                    if d_mh < best_d:
                        best_d = d_mh
                        best_e = (ui, v, d_mh)
        if best_e is None:
            for u in np.where(in_tree)[0]:
                ui = int(u)
                for v in np.where(~in_tree)[0]:
                    vi = int(v)
                    d_mh = _mh_dist(ui, vi)
                    if d_mh < best_d:
                        best_d = d_mh
                        best_e = (ui, vi, d_mh)
        mst_edges.append(best_e)
        in_tree[best_e[1]] = True

    Z = mst_to_linkage_matrix(mst_edges, n)
    return ClusteringResult(
        mst_edges=mst_edges,
        linkage_matrix=Z,
        total_shots=0,
        total_qpu_calls=0,
        edge_shots_map={},
    )


def run_hq_slink(
    estimator: QuantumJaccardEstimator,
    m_0: int = 64,
    m_max: int = 512,
    delta: float = 0.05,
    start_node: int = 0,
    bound_method: Optional[BoundMethod] = None,
    allocation_strategy: AllocationStrategy = "lucb",
    clip_pmax: bool = True,
    use_l1_pruning: bool = True,
    use_domination_pruning: bool = True,
    anytime_correction: bool = False,
    confidence_mode: Literal["nominal", "anytime", "union_bound_anytime"] = "nominal",
    orthogonal_cap_shots: Optional[int] = None,
    use_minhash_prefilter: bool = False,
    minhash_top_k: Optional[int] = None,
    minhash_n_hashes: int = 64,
    refine_mst_edges: Literal["none", "order", "full"] = "none",
    record_logs: bool = True,
) -> ClusteringResult:
    """Run HQ-SLINK (configurable across Vanilla Hoeffding+RR, Successive Elimination,
    Exact-PAC HQ-SLINK+, and Fast-Heuristic MinHash+HQ-SLINK+).
    """
    n = estimator.n_samples
    if n < 2:
        raise ValueError("Dataset must contain at least 2 samples.")

    use_weighted = estimator.use_rem
    if bound_method is None:
        bound_method = "empirical_bernstein" if use_weighted else "clopper_pearson"
    elif use_weighted and bound_method == "clopper_pearson":
        # Clopper-Pearson applies to unweighted {0, 1} Bernoulli hits; use Empirical Bernstein for REM weights
        bound_method = "empirical_bernstein"

    # Rigorous finite-sample confidence scaling across sequential looks and edge universe
    num_doubling_rounds = max(1, int(math.ceil(math.log2(max(2, m_max / max(1, m_0))))) + 1)
    n_pairs = max(1, n * (n - 1) // 2)
    if confidence_mode == "union_bound_anytime":
        delta_eff = delta / (n_pairs * num_doubling_rounds)
    elif confidence_mode == "anytime" or anytime_correction:
        delta_eff = delta / num_doubling_rounds
    else:
        delta_eff = delta

    w = estimator.l1_norms
    cand_adj = None
    if use_minhash_prefilter:
        k_mh = minhash_top_k if minhash_top_k is not None else max(8, int(math.ceil(3.0 * math.log2(max(2, n)))))
        cand_adj = minhash_candidate_graph(
            estimator.X, top_k=k_mh, n_hashes=minhash_n_hashes, seed=estimator.seed or 42
        )

    v_tree = {start_node}
    v_rem = [i for i in range(n) if i != start_node]
    frontier: List[EdgeState] = []
    mst_edges: List[Tuple[int, int, float]] = []
    mst_edge_states: List[EdgeState] = []
    edge_shots_map: Dict[Tuple[int, int], int] = {}
    total_shots = 0
    total_qpu_calls = 0
    step_logs: List[Dict[str, object]] = []

    newest_node = start_node

    for step_idx in range(1, n):
        # 1. Create new frontier edges from the most recently added tree node to all v in v_rem
        new_edges: List[EdgeState] = []
        for v in v_rem:
            if cand_adj is not None and v not in cand_adj[newest_node]:
                continue
            d_lb = l1_jaccard_lower_bound(w[newest_node], w[v]) if clip_pmax else 0.0
            new_edges.append(
                EdgeState(
                    u=newest_node,
                    v=v,
                    w_u=float(w[newest_node]),
                    w_v=float(w[v]),
                    d_hat=0.5 * (d_lb + 1.0),
                    L=d_lb,
                    U=1.0,
                )
            )
        # Fallback: if MinHash graph has no cross-cut edge for current tree (should not happen due to connectivity),
        # fall back to remaining vertices for this step.
        if not frontier and not new_edges:
            for v in v_rem:
                d_lb = l1_jaccard_lower_bound(w[newest_node], w[v]) if clip_pmax else 0.0
                new_edges.append(
                    EdgeState(
                        u=newest_node,
                        v=v,
                        w_u=float(w[newest_node]),
                        w_v=float(w[v]),
                        d_hat=0.5 * (d_lb + 1.0),
                        L=d_lb,
                        U=1.0,
                    )
                )

        if not use_l1_pruning:
            # Paper Algorithm 1: evaluate all new frontier edges immediately with m_0 shots
            batch_req = [(e.u, e.v, m_0) for e in new_edges]
            batch_res = estimator.sample_edges(batch_req)
            total_shots += sum(r[1] for r in batch_res)
            total_qpu_calls += len(batch_req)
            for e, res in zip(new_edges, batch_res):
                _update_edge_from_sample(
                    e, res, delta_eff, bound_method, clip_pmax, use_weighted, estimator.abs_bound
                )
                edge_shots_map[(min(e.u, e.v), max(e.u, e.v))] = e.shots
            frontier.extend(new_edges)
        else:
            # Improved: add unevaluated new edges to frontier, prune dominated per-vertex,
            # and lazily evaluate only edges whose L1 lower bound can compete with U_min.
            frontier.extend(new_edges)

        # 2. Optional per-vertex domination pruning in F (keeps F small across Prim steps)
        if use_domination_pruning:
            by_v: Dict[int, List[EdgeState]] = {}
            for e in frontier:
                by_v.setdefault(e.v, []).append(e)
            pruned_frontier: List[EdgeState] = []
            for v, edges_to_v in by_v.items():
                u_v_min = min(e.U for e in edges_to_v)
                for e in edges_to_v:
                    if e.L <= u_v_min + 1e-12:
                        pruned_frontier.append(e)
            frontier = pruned_frontier

        active: List[EdgeState] = list(frontier)

        # If lazy L1 pruning is enabled, evaluate unevaluated edges in `active` only when needed
        if use_l1_pruning:
            # First ensure at least one evaluated edge exists (evaluate lowest-L tier if none)
            evaluated = [e for e in active if e.shots > 0]
            if not evaluated:
                min_l = min(e.L for e in active)
                seed_batch = [e for e in active if e.shots == 0 and e.L <= min_l + 1e-12]
                batch_req = [(e.u, e.v, m_0) for e in seed_batch]
                batch_res = estimator.sample_edges(batch_req)
                total_shots += sum(r[1] for r in batch_res)
                total_qpu_calls += len(batch_req)
                for e, res in zip(seed_batch, batch_res):
                    _update_edge_from_sample(
                        e, res, delta_eff, bound_method, clip_pmax, use_weighted, estimator.abs_bound
                    )
                    edge_shots_map[(min(e.u, e.v), max(e.u, e.v))] = e.shots

            # Iteratively evaluate any unevaluated edges whose L <= current U_min
            while True:
                u_min = min(e.U for e in active)
                to_eval = [e for e in active if e.shots == 0 and e.L <= u_min + 1e-12]
                if not to_eval:
                    # Prune all remaining unevaluated edges with L > u_min (saved at 0 shots!)
                    active = [e for e in active if e.L <= u_min + 1e-12]
                    break
                batch_req = [(e.u, e.v, m_0) for e in to_eval]
                batch_res = estimator.sample_edges(batch_req)
                total_shots += sum(r[1] for r in batch_res)
                total_qpu_calls += len(batch_req)
                for e, res in zip(to_eval, batch_res):
                    _update_edge_from_sample(
                        e, res, delta_eff, bound_method, clip_pmax, use_weighted, estimator.abs_bound
                    )
                    edge_shots_map[(min(e.u, e.v), max(e.u, e.v))] = e.shots

        # 3. Adaptive Shot Allocation Loop
        pruned_log = []
        while len(active) > 1 and min(e.shots for e in active) < m_max:
            u_min = min(e.U for e in active)
            next_active = [e for e in active if e.L <= u_min + 1e-12]
            if record_logs and len(next_active) < len(active):
                pruned_log.append((u_min, len(active) - len(next_active)))
            active = next_active

            if len(active) <= 1 or min(e.shots for e in active) >= m_max:
                break

            e_best_now = min(active, key=lambda e: (e.d_hat, e.U, e.u, e.v))
            if (
                orthogonal_cap_shots is not None
                and u_min >= 1.0 - 1e-12
                and min(e.shots for e in active) >= orthogonal_cap_shots
                and max(e.p_hat for e in active) <= 0.05
            ):
                break

            if allocation_strategy == "round_robin_doubling":
                targets = [e for e in active if e.shots < m_max]
            else:
                # LUCB: refine the empirical best edge (to lower U_min) and the toughest challenger
                # (lowest L among remaining edges) that still have budget < m_max.
                e_best = e_best_now
                others = [e for e in active if e is not e_best]
                e_challenger = min(others, key=lambda e: (e.L, e.d_hat, e.u, e.v))

                targets = []
                if e_best.shots < m_max:
                    targets.append(e_best)
                if e_challenger.shots < m_max:
                    targets.append(e_challenger)
                elif len(targets) == 0:
                    under_cap = [e for e in active if e.shots < m_max]
                    if under_cap:
                        targets.append(min(under_cap, key=lambda e: (e.L, e.d_hat)))

            if not targets:
                break

            batch_req = []
            for e in targets:
                add_shots = min(max(m_0, e.shots), m_max - e.shots)
                if add_shots > 0:
                    batch_req.append((e.u, e.v, add_shots))

            batch_res = estimator.sample_edges(batch_req)
            total_shots += sum(r[1] for r in batch_res)
            total_qpu_calls += len(batch_req)
            for e, res in zip(targets, batch_res):
                _update_edge_from_sample(
                    e, res, delta_eff, bound_method, clip_pmax, use_weighted, estimator.abs_bound
                )
                edge_shots_map[(min(e.u, e.v), max(e.u, e.v))] = e.shots

        # 4. Select winning MST edge
        e_star = min(active, key=lambda e: (e.d_hat, e.U, min(e.u, e.v), max(e.u, e.v)))
        mst_edge_states.append(e_star)
        mst_edges.append((e_star.u, e_star.v, float(e_star.d_hat)))

        v_star = e_star.v
        v_tree.add(v_star)
        v_rem.remove(v_star)
        frontier = [e for e in frontier if e.v != v_star]
        newest_node = v_star

        if record_logs:
            step_logs.append(
                {
                    "step": step_idx,
                    "selected_edge": (e_star.u, e_star.v),
                    "d_hat_J": round(e_star.d_hat, 4),
                    "shots_on_selected": e_star.shots,
                    "surviving_before_select": len(active),
                    "cumulative_shots": total_shots,
                }
            )

    # 5. Optional Post-MST Refinement (Stage 4.5): stabilize dendrogram merge order & heights
    if refine_mst_edges == "full":
        need = [e for e in mst_edge_states if e.shots < m_max]
        if need:
            batch_req = [(e.u, e.v, m_max - e.shots) for e in need]
            batch_res = estimator.sample_edges(batch_req)
            total_shots += sum(r[1] for r in batch_res)
            total_qpu_calls += len(batch_req)
            for e, res in zip(need, batch_res):
                _update_edge_from_sample(
                    e, res, delta_eff, bound_method, clip_pmax, use_weighted, estimator.abs_bound
                )
                edge_shots_map[(min(e.u, e.v), max(e.u, e.v))] = e.shots
    elif refine_mst_edges == "order":
        while True:
            ordered = sorted(mst_edge_states, key=lambda e: (e.d_hat, e.U, min(e.u, e.v), max(e.u, e.v)))
            to_refine_set = set()
            for idx in range(len(ordered) - 1):
                e_a, e_b = ordered[idx], ordered[idx + 1]
                # Adjacent MST edges overlap in confidence interval => merge order uncertain
                if e_a.U > e_b.L + 1e-12:
                    if e_a.shots < m_max:
                        to_refine_set.add(id(e_a))
                    if e_b.shots < m_max:
                        to_refine_set.add(id(e_b))
            if not to_refine_set:
                break
            targets = [e for e in ordered if id(e) in to_refine_set]
            batch_req = [(e.u, e.v, min(max(m_0, e.shots), m_max - e.shots)) for e in targets]
            batch_res = estimator.sample_edges(batch_req)
            total_shots += sum(r[1] for r in batch_res)
            total_qpu_calls += len(batch_req)
            for e, res in zip(targets, batch_res):
                _update_edge_from_sample(
                    e, res, delta_eff, bound_method, clip_pmax, use_weighted, estimator.abs_bound
                )
                edge_shots_map[(min(e.u, e.v), max(e.u, e.v))] = e.shots

    mst_edges = [(e.u, e.v, float(e.d_hat)) for e in mst_edge_states]
    Z = mst_to_linkage_matrix(mst_edges, n)
    return ClusteringResult(
        mst_edges=mst_edges,
        linkage_matrix=Z,
        total_shots=total_shots,
        total_qpu_calls=total_qpu_calls,
        edge_shots_map=edge_shots_map,
        step_logs=step_logs,
    )


def hq_slink_paper(
    estimator: QuantumJaccardEstimator,
    m_0: int = 64,
    m_max: int = 512,
    delta: float = 0.05,
    start_node: int = 0,
) -> ClusteringResult:
    """Vanilla Hoeffding + Round-Robin baseline (unclipped overlap, no L1/domination pruning)."""
    return run_hq_slink(
        estimator=estimator,
        m_0=m_0,
        m_max=m_max,
        delta=delta,
        start_node=start_node,
        bound_method="hoeffding",
        allocation_strategy="round_robin_doubling",
        clip_pmax=False,
        use_l1_pruning=False,
        use_domination_pruning=False,
        confidence_mode="nominal",
    )


def successive_elimination_slink(
    estimator: QuantumJaccardEstimator,
    m_0: int = 64,
    m_max: int = 512,
    delta: float = 0.05,
    start_node: int = 0,
    union_bound: bool = True,
) -> ClusteringResult:
    """Standard Successive Elimination bandit baseline (Even-Dar style round-robin with valid bounds)."""
    return run_hq_slink(
        estimator=estimator,
        m_0=m_0,
        m_max=m_max,
        delta=delta,
        start_node=start_node,
        bound_method=None,  # Clopper-Pearson or Empirical Bernstein
        allocation_strategy="round_robin_doubling",
        clip_pmax=True,
        use_l1_pruning=False,
        use_domination_pruning=False,
        confidence_mode="union_bound_anytime" if union_bound else "nominal",
    )


def hq_slink_exact_pac(
    estimator: QuantumJaccardEstimator,
    m_0: int = 64,
    m_max: int = 512,
    delta: float = 0.05,
    start_node: int = 0,
    refine_mst_edges: Literal["none", "order", "full"] = "order",
) -> ClusteringResult:
    """Strict PAC-guaranteed HQ-SLINK+ (Theorem 1 & Lemma 1).

    Uses anytime union-bound calibration, p_max clipping, L1 zero-shot pruning,
    per-vertex domination pruning, and LUCB without approximate early-stop or MinHash.
    """
    return run_hq_slink(
        estimator=estimator,
        m_0=m_0,
        m_max=m_max,
        delta=delta,
        start_node=start_node,
        bound_method=None,
        allocation_strategy="lucb",
        clip_pmax=True,
        use_l1_pruning=True,
        use_domination_pruning=True,
        confidence_mode="union_bound_anytime",
        orthogonal_cap_shots=None,
        use_minhash_prefilter=False,
        refine_mst_edges=refine_mst_edges,
    )


def hq_slink_improved(
    estimator: QuantumJaccardEstimator,
    m_0: int = 64,
    m_max: int = 512,
    delta: float = 0.05,
    start_node: int = 0,
    anytime_correction: bool = True,
    confidence_mode: Literal["nominal", "anytime", "union_bound_anytime"] = "union_bound_anytime",
    orthogonal_cap_shots: Optional[int] = -1,
    use_minhash_prefilter: bool = False,
    minhash_top_k: Optional[int] = None,
    minhash_n_hashes: int = 64,
    refine_mst_edges: Literal["none", "order", "full"] = "order",
) -> ClusteringResult:
    """HQ-SLINK+ (Fast/Accelerated mode with optional orthogonal-cut early stop and MinHash)."""
    ortho_cap = min(m_max, 2 * m_0) if orthogonal_cap_shots == -1 else orthogonal_cap_shots
    return run_hq_slink(
        estimator=estimator,
        m_0=m_0,
        m_max=m_max,
        delta=delta,
        start_node=start_node,
        bound_method=None,
        allocation_strategy="lucb",
        clip_pmax=True,
        use_l1_pruning=True,
        use_domination_pruning=True,
        anytime_correction=anytime_correction,
        confidence_mode=confidence_mode,
        orthogonal_cap_shots=ortho_cap,
        use_minhash_prefilter=use_minhash_prefilter,
        minhash_top_k=minhash_top_k,
        minhash_n_hashes=minhash_n_hashes,
        refine_mst_edges=refine_mst_edges,
    )
