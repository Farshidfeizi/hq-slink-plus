"""Quantum module: Destructive SWAP Test, NISQ noise simulation, and Tensored REM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .bounds import max_feasible_overlap

BackendMode = Literal["qiskit_aer", "analytic_shot"]
SwapType = Literal["destructive", "standard"]


def make_nisq_noise_model(
    readout_err: float = 0.025,
    p_1q: float = 0.0005,
    p_2q: float = 0.01,
    seed: Optional[int] = None,
):
    """Build a realistic IBM-Quantum-style NISQ noise model for Qiskit Aer."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    noise_model = NoiseModel()
    ro_err = ReadoutError([[1.0 - readout_err, readout_err], [readout_err, 1.0 - readout_err]])
    noise_model.add_all_qubit_readout_error(ro_err)

    err_1q = depolarizing_error(p_1q, 1)
    err_2q = depolarizing_error(p_2q, 2)
    noise_model.add_all_qubit_quantum_error(err_1q, ["rz", "sx", "x", "h", "u", "u1", "u2", "u3"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cx"])
    return noise_model


def make_asymmetric_crosstalk_noise_model(
    ro_p01: float = 0.020,
    ro_p10: float = 0.050,
    p_1q: float = 0.0006,
    p_2q: float = 0.010,
    p_crosstalk_zz: float = 0.004,
):
    """Build an asymmetric T1-biased readout + gate depolarizing/ZZ-crosstalk NISQ noise model.

    Models realistic asymmetric measurement decay (P(0|1) > P(1|0)) plus coherent/stochastic
    phase crosstalk on CX operations that breaks uniform symmetric tensor assumptions slightly.
    """
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error

    noise_model = NoiseModel()
    ro_err = ReadoutError([[1.0 - ro_p01, ro_p01], [ro_p10, 1.0 - ro_p10]])
    noise_model.add_all_qubit_readout_error(ro_err)

    err_1q = depolarizing_error(p_1q, 1)
    err_2q = depolarizing_error(p_2q, 2).compose(
        pauli_error([("II", 1.0 - p_crosstalk_zz), ("ZZ", p_crosstalk_zz)])
    )
    noise_model.add_all_qubit_quantum_error(err_1q, ["rz", "sx", "x", "h", "u", "u1", "u2", "u3"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cx"])
    return noise_model


@dataclass
class TensoredReadoutMitigator:
    """Exact O(n) tensored readout error mitigation for Destructive SWAP Test."""

    pair_weights: List[np.ndarray]  # Each shape (4,) for (00, 01, 10, 11)
    abs_bound: float
    depolarizing_scale: float = 1.0  # 1 / (1 - gamma), >= 1.0

    @classmethod
    def from_confusion_matrices(
        cls,
        matrices_a: Sequence[np.ndarray],
        matrices_b: Sequence[np.ndarray],
        depolarizing_scale: float = 1.0,
    ) -> "TensoredReadoutMitigator":
        v_swap = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64)
        pair_weights: List[np.ndarray] = []
        abs_bound = 1.0
        for ma, mb in zip(matrices_a, matrices_b):
            inv_a = np.linalg.inv(ma)
            inv_b = np.linalg.inv(mb)
            w_m = np.kron(inv_a.T, inv_b.T) @ v_swap
            pair_weights.append(w_m)
            abs_bound *= float(np.max(np.abs(w_m)))
        return cls(
            pair_weights=pair_weights,
            abs_bound=abs_bound * depolarizing_scale,
            depolarizing_scale=depolarizing_scale,
        )

    def evaluate_counts(self, counts: Dict[str, int]) -> Tuple[int, int, float, float]:
        """Return (even_hits, total_shots, sum_y, sum_y2) from Qiskit counts."""
        total_shots = 0
        even_hits = 0
        sum_y = 0.0
        sum_y2 = 0.0
        n_pairs = len(self.pair_weights)

        for bitstring, cnt in counts.items():
            parts = bitstring.strip().split()
            if len(parts) == 2:
                b_str, a_str = parts[0], parts[1]
            else:
                flat = bitstring.replace(" ", "")
                b_str, a_str = flat[:n_pairs], flat[n_pairs:]

            parity = 0
            weight = self.depolarizing_scale
            for idx in range(n_pairs):
                a_bit = 1 if a_str[idx] == "1" else 0
                b_bit = 1 if b_str[idx] == "1" else 0
                parity ^= a_bit & b_bit
                weight *= float(self.pair_weights[idx][(a_bit << 1) | b_bit])

            total_shots += cnt
            if parity == 0:
                even_hits += cnt
            sum_y += cnt * weight
            sum_y2 += cnt * (weight * weight)

        return even_hits, total_shots, sum_y, sum_y2


def _binary_to_amplitude_vector(x: np.ndarray, n_qubits: int) -> np.ndarray:
    """Encode binary vector x into normalized 2^n_qubits amplitude state (Eq. 3)."""
    norm_l1 = float(np.sum(x))
    dim_pad = 1 << n_qubits
    vec = np.zeros(dim_pad, dtype=np.float64)
    if norm_l1 <= 0.0:
        vec[0] = 1.0
        return vec
    vec[: len(x)] = x.astype(np.float64) / math.sqrt(norm_l1)
    return vec


def _append_sparse_prefix_tree(qc, reg, indices: List[int], remaining_bits: List[int], ctrls: List[Tuple[int, int]]) -> None:
    """Recursively prepare equal superposition over `indices` using minimal controlled rotations."""
    from qiskit.circuit.library import RYGate, XGate

    if not indices or not remaining_bits:
        return

    # 1. Factor out any bits that are identically 0 or 1 across all remaining indices (saves CNOTs!)
    varying_bits: List[int] = []
    for b in remaining_bits:
        ones = sum(1 for idx in indices if (idx >> b) & 1)
        if ones == len(indices):
            if not ctrls:
                qc.x(reg[b])
            elif len(ctrls) == 1:
                c_bit, c_val = ctrls[0]
                if c_val == 0:
                    qc.x(reg[c_bit])
                qc.cx(reg[c_bit], reg[b])
                if c_val == 0:
                    qc.x(reg[c_bit])
            else:
                ctrl_state = "".join(str(v) for _, v in reversed(ctrls))
                gate = XGate().control(len(ctrls), ctrl_state=ctrl_state)
                qc.append(gate, [reg[c] for c, _ in ctrls] + [reg[b]])
        elif ones > 0:
            varying_bits.append(b)

    if not varying_bits:
        return

    # 2. Split on the first varying bit
    b = varying_bits[0]
    rest = varying_bits[1:]
    s0 = [idx for idx in indices if not ((idx >> b) & 1)]
    s1 = [idx for idx in indices if (idx >> b) & 1]
    theta = 2.0 * math.acos(math.sqrt(len(s0) / len(indices)))

    if not ctrls:
        qc.ry(theta, reg[b])
    else:
        ctrl_state = "".join(str(v) for _, v in reversed(ctrls))
        gate = RYGate(theta).control(len(ctrls), ctrl_state=ctrl_state)
        qc.append(gate, [reg[c] for c, _ in ctrls] + [reg[b]])

    _append_sparse_prefix_tree(qc, reg, s0, rest, ctrls + [(b, 0)])
    _append_sparse_prefix_tree(qc, reg, s1, rest, ctrls + [(b, 1)])


def prepare_sparse_binary_state(qc, reg, x: np.ndarray, n_qubits: int) -> None:
    """Prepare |psi_x> using sparse prefix-tree synthesis when it beats dense synthesis."""
    from qiskit.circuit.library import StatePreparation

    active = [int(i) for i in np.flatnonzero(x)]
    if len(active) == 0:
        return
    # SparsePrefixTree CNOTs grow ~1.45*s^2 + 2n whereas dense StatePreparation grows ~1.3*2^n,
    # so the empirical CNOT crossover occurs around s <= O(2^{n/2}) (<= 3, 6, 14, 28 for n=4, 6, 8, 10).
    if n_qubits <= 4:
        sparse_limit = 3
    elif n_qubits <= 6:
        sparse_limit = 6
    else:
        sparse_limit = max(6, int(0.9 * (2.0 ** (n_qubits / 2.0))))
    if len(active) <= sparse_limit:
        _append_sparse_prefix_tree(qc, reg, active, list(range(n_qubits - 1, -1, -1)), [])
    else:
        qc.append(StatePreparation(_binary_to_amplitude_vector(x, n_qubits)), reg)


def _counts_to_unmitigated_stats(counts: Dict[str, int], n_qubits: int) -> Tuple[int, int, float, float]:
    """Compute (even_hits, total_shots, sum_y, sum_y2) without mitigation."""
    total_shots = 0
    even_hits = 0
    for bitstring, cnt in counts.items():
        parts = bitstring.strip().split()
        if len(parts) == 2:
            b_str, a_str = parts[0], parts[1]
        else:
            flat = bitstring.replace(" ", "")
            b_str, a_str = flat[:n_qubits], flat[n_qubits:]

        parity = 0
        for idx in range(n_qubits):
            if a_str[idx] == "1" and b_str[idx] == "1":
                parity ^= 1

        total_shots += cnt
        if parity == 0:
            even_hits += cnt

    sum_y = float(2 * even_hits - total_shots)
    sum_y2 = float(total_shots)
    return even_hits, total_shots, sum_y, sum_y2


def _standard_swap_counts_to_stats(counts: Dict[str, int]) -> Tuple[int, int, float, float]:
    """Compute (zero_hits, total_shots, sum_y, sum_y2) from 1-bit Standard SWAP Test ancilla counts."""
    total_shots = 0
    zero_hits = 0
    for bitstring, cnt in counts.items():
        b_clean = bitstring.strip().replace(" ", "")
        total_shots += cnt
        if b_clean[-1] == "0":
            zero_hits += cnt
    sum_y = float(2 * zero_hits - total_shots)
    sum_y2 = float(total_shots)
    return zero_hits, total_shots, sum_y, sum_y2


class QuantumJaccardEstimator:
    """Hybrid quantum-classical overlap & Jaccard distance estimator (Section 3.1)."""

    def __init__(
        self,
        X: np.ndarray,
        mode: BackendMode = "qiskit_aer",
        swap_type: SwapType = "destructive",
        noise_model=None,
        use_rem: bool = False,
        use_depolarizing_calibration: bool = False,
        cal_shots: int = 4096,
        optimization_level: int = 1,
        fast_ideal_statevector: bool = True,
        use_sparse_prep: bool = True,
        seed: Optional[int] = 42,
    ) -> None:
        self.X = np.asarray(X, dtype=np.uint8)
        self.n_samples, self.dim = self.X.shape
        self.n_qubits = max(1, math.ceil(math.log2(max(2, self.dim))))
        self.l1_norms = np.sum(self.X, axis=1, dtype=np.float64)
        self.mode: BackendMode = mode
        self.swap_type: SwapType = swap_type
        self.noise_model = noise_model
        # Tensored Bell-parity REM applies to the 2n-qubit destructive SWAP test
        self.use_rem = bool(
            use_rem and mode == "qiskit_aer" and noise_model is not None and swap_type == "destructive"
        )
        self.use_depolarizing_calibration = bool(
            use_depolarizing_calibration and mode == "qiskit_aer" and noise_model is not None
        )
        self.cal_shots = cal_shots
        self.optimization_level = optimization_level
        self.fast_ideal_statevector = fast_ideal_statevector
        self.use_sparse_prep = use_sparse_prep
        self.seed = seed
        self._rng = np.random.default_rng(seed)

        self._amplitudes = [_binary_to_amplitude_vector(self.X[i], self.n_qubits) for i in range(self.n_samples)]
        self._sim = None
        self._rem: Optional[TensoredReadoutMitigator] = None
        self._circuit_cache: Dict[Tuple[int, int, str], object] = {}

        if self.mode == "qiskit_aer":
            self._init_qiskit_backend()

    @property
    def total_qubits(self) -> int:
        return (2 * self.n_qubits + 1) if self.swap_type == "standard" else (2 * self.n_qubits)

    @property
    def abs_bound(self) -> float:
        return self._rem.abs_bound if self._rem is not None else 1.0

    def _next_aer_seed(self) -> Optional[int]:
        if self.seed is None:
            return None
        return int(self._rng.integers(1, 2**31 - 1))

    def _init_qiskit_backend(self) -> None:
        from qiskit_aer import AerSimulator

        if self.noise_model is not None:
            self._sim = AerSimulator(noise_model=self.noise_model)
        else:
            self._sim = AerSimulator(method="statevector")

        if self.use_rem:
            self._calibrate_mitigation()

    def build_swap_circuit(self, i: int, j: int, force_gate_synth: bool = False):
        """Construct Destructive or Standard Ancilla SWAP Test circuit for |psi_i> and |psi_j>."""
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
        from qiskit.circuit.library import StatePreparation

        key = (i, j, f"{self.swap_type}:{'synth' if force_gate_synth else 'run'}")
        if key in self._circuit_cache:
            return self._circuit_cache[key]

        n = self.n_qubits
        reg_a = QuantumRegister(n, "a")
        reg_b = QuantumRegister(n, "b")
        use_fast_sv = (self.noise_model is None) and self.fast_ideal_statevector and (not force_gate_synth)

        if self.swap_type == "standard":
            anc = QuantumRegister(1, "anc")
            c_anc = ClassicalRegister(1, "canc")
            qc = QuantumCircuit(anc, reg_a, reg_b, c_anc)
            if use_fast_sv:
                # Circuit qubit order is anc(0), reg_a, reg_b
                sv_0 = np.array([1.0, 0.0], dtype=np.complex128)
                qc.set_statevector(np.kron(self._amplitudes[j], np.kron(self._amplitudes[i], sv_0)))
            elif self.use_sparse_prep:
                prepare_sparse_binary_state(qc, reg_a, self.X[i], n)
                prepare_sparse_binary_state(qc, reg_b, self.X[j], n)
            else:
                qc.append(StatePreparation(self._amplitudes[i]), reg_a)
                qc.append(StatePreparation(self._amplitudes[j]), reg_b)

            qc.h(anc[0])
            for m in range(n):
                qc.cswap(anc[0], reg_a[m], reg_b[m])
            qc.h(anc[0])
            qc.measure(anc[0], c_anc[0])
        else:
            cr_a = ClassicalRegister(n, "ca")
            cr_b = ClassicalRegister(n, "cb")
            qc = QuantumCircuit(reg_a, reg_b, cr_a, cr_b)

            if use_fast_sv:
                qc.set_statevector(np.kron(self._amplitudes[j], self._amplitudes[i]))
            elif self.use_sparse_prep:
                prepare_sparse_binary_state(qc, reg_a, self.X[i], n)
                prepare_sparse_binary_state(qc, reg_b, self.X[j], n)
            else:
                qc.append(StatePreparation(self._amplitudes[i]), reg_a)
                qc.append(StatePreparation(self._amplitudes[j]), reg_b)

            for m in range(n):
                qc.cx(reg_a[m], reg_b[m])
                qc.h(reg_a[m])

            qc.measure(reg_a, cr_a)
            qc.measure(reg_b, cr_b)

        if self.noise_model is not None or force_gate_synth:
            qc = transpile(
                qc,
                basis_gates=["cx", "rz", "sx", "x"],
                optimization_level=self.optimization_level,
                seed_transpiler=self.seed,
            )
        elif not use_fast_sv:
            qc = transpile(
                qc,
                backend=self._sim,
                optimization_level=self.optimization_level,
                seed_transpiler=self.seed,
            )

        if self.total_qubits <= 16:
            self._circuit_cache[key] = qc
        return qc

    def build_destructive_swap_circuit(self, i: int, j: int):
        """Backward-compatible alias to build_swap_circuit."""
        return self.build_swap_circuit(i, j, force_gate_synth=False)

    def circuit_resource_stats(self, i: int, j: int) -> Dict[str, int]:
        """Return exact IBM-basis transpiled qubits, depth, and CNOT counts for pair (i, j)."""
        qc = self.build_swap_circuit(i, j, force_gate_synth=True)
        ops = qc.count_ops()
        return {
            "qubits": int(qc.num_qubits),
            "depth": int(qc.depth()),
            "cx_count": int(ops.get("cx", 0)),
            "sq_gates": int(sum(v for k, v in ops.items() if k in {"rz", "sx", "x"})),
        }

    def _calibrate_mitigation(self) -> None:
        """Run 2 calibration circuits (all-0 and all-1) for O(n) tensored REM."""
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile

        n = self.n_qubits
        reg_a = QuantumRegister(n, "a")
        reg_b = QuantumRegister(n, "b")
        cr_a = ClassicalRegister(n, "ca")
        cr_b = ClassicalRegister(n, "cb")

        qc0 = QuantumCircuit(reg_a, reg_b, cr_a, cr_b)
        qc0.measure(reg_a, cr_a)
        qc0.measure(reg_b, cr_b)

        qc1 = QuantumCircuit(reg_a, reg_b, cr_a, cr_b)
        qc1.x(reg_a)
        qc1.x(reg_b)
        qc1.measure(reg_a, cr_a)
        qc1.measure(reg_b, cr_b)

        cals = transpile([qc0, qc1], backend=self._sim, optimization_level=0, seed_transpiler=self.seed)
        res = self._sim.run(cals, shots=self.cal_shots, seed_simulator=self._next_aer_seed()).result()
        c0 = res.get_counts(0)
        c1 = res.get_counts(1)

        def _marginal_ones(counts: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
            a_ones = np.zeros(n, dtype=np.float64)
            b_ones = np.zeros(n, dtype=np.float64)
            tot = 0
            for bs, cnt in counts.items():
                b_str, a_str = bs.strip().split()
                tot += cnt
                for idx in range(n):
                    if a_str[idx] == "1":
                        a_ones[idx] += cnt
                    if b_str[idx] == "1":
                        b_ones[idx] += cnt
            return a_ones / max(1, tot), b_ones / max(1, tot)

        a1_given_0, b1_given_0 = _marginal_ones(c0)
        a1_given_1, b1_given_1 = _marginal_ones(c1)

        matrices_a = []
        matrices_b = []
        for idx in range(n):
            ma = np.array(
                [[1.0 - a1_given_0[idx], 1.0 - a1_given_1[idx]], [a1_given_0[idx], a1_given_1[idx]]],
                dtype=np.float64,
            )
            mb = np.array(
                [[1.0 - b1_given_0[idx], 1.0 - b1_given_1[idx]], [b1_given_0[idx], b1_given_1[idx]]],
                dtype=np.float64,
            )
            matrices_a.append(ma)
            matrices_b.append(mb)

        self._rem = TensoredReadoutMitigator.from_confusion_matrices(matrices_a, matrices_b, depolarizing_scale=1.0)

        if self.use_depolarizing_calibration and self.n_samples > 0:
            ref_idx = int(np.argmin(self.l1_norms))
            qc_ref = self.build_swap_circuit(ref_idx, ref_idx)
            ref_counts = self._sim.run(
                qc_ref, shots=self.cal_shots, seed_simulator=self._next_aer_seed()
            ).result().get_counts()
            _, _, sum_y, _ = self._rem.evaluate_counts(ref_counts)
            p_ref = sum_y / self.cal_shots
            if 0.2 < p_ref < 1.0:
                scale = min(1.0 / p_ref, 3.0)
                self._rem = TensoredReadoutMitigator.from_confusion_matrices(
                    matrices_a, matrices_b, depolarizing_scale=scale
                )

    def sample_edges(self, edge_shots: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int, float, float]]:
        """Execute SWAP Test for a batch of (i, j, shots) requests.

        Returns a list of (even_or_zero_hits, total_shots, sum_y, sum_y2) per request.
        Each Aer call draws a fresh seed from `self._rng` to guarantee independent shot batches.
        """
        if not edge_shots:
            return []

        if self.mode == "analytic_shot":
            results: List[Tuple[int, int, float, float]] = []
            for i, j, shots in edge_shots:
                if shots <= 0:
                    results.append((0, 0, 0.0, 0.0))
                    continue
                if i == j:
                    p_true = 1.0
                else:
                    wi, wj = self.l1_norms[i], self.l1_norms[j]
                    if wi <= 0.0 or wj <= 0.0:
                        p_true = 0.0
                    else:
                        dot = float(np.dot(self.X[i], self.X[j]))
                        p_true = min(max_feasible_overlap(wi, wj), (dot * dot) / (wi * wj))
                q_true = 0.5 * (1.0 + p_true)
                even_hits = int(self._rng.binomial(shots, q_true))
                sum_y = float(2 * even_hits - shots)
                sum_y2 = float(shots)
                results.append((even_hits, shots, sum_y, sum_y2))
            return results

        by_shots: Dict[int, List[int]] = {}
        for idx, (_, _, shots) in enumerate(edge_shots):
            by_shots.setdefault(shots, []).append(idx)

        results = [(0, 0, 0.0, 0.0)] * len(edge_shots)
        max_batch = 4 if self.total_qubits >= 18 else (16 if self.total_qubits >= 14 else 64)
        for shots, indices in by_shots.items():
            if shots <= 0:
                continue
            for chunk_start in range(0, len(indices), max_batch):
                chunk_idx = indices[chunk_start : chunk_start + max_batch]
                sub_circuits = [
                    self.build_swap_circuit(edge_shots[idx][0], edge_shots[idx][1])
                    for idx in chunk_idx
                ]
                job = self._sim.run(sub_circuits, shots=shots, seed_simulator=self._next_aer_seed())
                res = job.result()
                for local_pos, orig_idx in enumerate(chunk_idx):
                    counts = res.get_counts(local_pos)
                    if self.swap_type == "standard":
                        results[orig_idx] = _standard_swap_counts_to_stats(counts)
                    elif self._rem is not None:
                        results[orig_idx] = self._rem.evaluate_counts(counts)
                    else:
                        results[orig_idx] = _counts_to_unmitigated_stats(counts, self.n_qubits)

        return results
