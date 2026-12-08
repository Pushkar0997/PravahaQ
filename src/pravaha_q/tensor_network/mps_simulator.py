"""
Genuine Matrix Product State (MPS) Tensor Network Simulator
===========================================================
Executes `QuantumCircuitIR` on a 1D chain of rank-3 MPS tensors A^{[q]}_{alpha, s_q, beta}
WITHOUT ever calling `ising.diagonal_vector()` or allocating a 2^N statevector:
  1. Evolves all 1-qubit gates in O(chi^2) and adjacent 2-qubit gates via SVD in O(chi^3)
     natively on the resolved array backend (`numpy` CPU or `cupy` CUDA GPU).
  2. Routes non-adjacent 2-qubit gates CX(u, v) (|u - v| > 1) via a chain of adjacent
     MPS SWAP contractions along u -> v and back.
  3. Tracks cumulative SVD truncation error:
         eps_trunc = sqrt( sum_{step} sum_{k >= chi_max} sigma_k^2 ).
  4. Evaluates exact Pauli string expectations <psi_MPS| P |psi_MPS> and Hamiltonian
     expectation <H_C> via 1D transfer-matrix contractions in O(N * chi^3).
  5. Samples bitstrings in vectorized shot batches via conditional chain-rule
     probabilities P(x_q | x_0, ..., x_{q-1}) in O(shots * N * chi^3) without 2^N enumeration.
  6. Converges to exact statevector simulation as `max_bond_dim` increases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass

if TYPE_CHECKING:
    from pravaha_q.compiler.circuit_ir import QuantumCircuitIR
from pravaha_q.tensor_network.gpu_backend import (
    ArrayBackend,
    BackendRequest,
    ComplexDTypeName,
    infer_xp,
    resolve_array_backend,
    resolve_complex_dtype,
    resolve_real_dtype,
    to_numpy,
)

_PAULI_RAW: dict[str, list[list[complex]]] = {
    "I": [[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0 + 0.0j]],
    "X": [[0.0 + 0.0j, 1.0 + 0.0j], [1.0 + 0.0j, 0.0 + 0.0j]],
    "Y": [[0.0 + 0.0j, -1.0j], [1.0j, 0.0 + 0.0j]],
    "Z": [[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, -1.0 + 0.0j]],
}

_CX_RAW: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0],
]

_CX_REV_RAW: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
]

_SWAP_RAW: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def _build_pauli_ops(xp: Any, complex_dtype: Any) -> dict[str, Any]:
    return {
        key: xp.asarray(mat, dtype=complex_dtype)
        for key, mat in _PAULI_RAW.items()
    }


def _build_two_qubit_gate_tensors(
    xp: Any, complex_dtype: Any
) -> tuple[Any, Any, Any]:
    cx = xp.asarray(_CX_RAW, dtype=complex_dtype).reshape(2, 2, 2, 2)
    cx_rev = xp.asarray(_CX_REV_RAW, dtype=complex_dtype).reshape(2, 2, 2, 2)
    swap = xp.asarray(_SWAP_RAW, dtype=complex_dtype).reshape(2, 2, 2, 2)
    return cx, cx_rev, swap


def _real_dtype_for_complex(xp: Any, complex_dtype: Any) -> Any:
    if complex_dtype == getattr(xp, "complex64", None):
        return xp.float32
    return xp.float64


@dataclass(frozen=True)
class MPSResult:
    """Result of genuine MPS tensor network circuit evolution and sampling."""

    num_qubits: int
    max_bond_dimension: int
    achieved_max_bond: int
    truncation_error: float
    best_bitstring: str
    best_energy: float
    expectation_energy: float
    bitstring_counts: dict[str, int] = field(default_factory=dict)
    bitstring_probabilities: dict[str, float] = field(default_factory=dict)
    backend_used: str = "numpy"
    dtype_used: str = "complex128"


AUTO_GPU_BOND_DIM_THRESHOLD = 64


class MPSSimulator:
    """Genuine 1D Matrix Product State (MPS) simulator with SVD truncation and batched chain sampling."""

    def __init__(
        self,
        max_bond_dim: int = 32,
        shots: int = 512,
        seed: int = 42,
        backend: BackendRequest = "numpy",
        dtype: ComplexDTypeName = "complex128",
        sample_batch_size: int = 256,
        device_id: int | None = None,
        array_backend: ArrayBackend | None = None,
    ) -> None:
        if sample_batch_size < 1:
            raise ValueError(
                f"sample_batch_size must be >= 1, got {sample_batch_size}."
            )
        self.max_bond_dim = max(max_bond_dim, 1)
        self.shots = shots
        self.seed = seed
        self.sample_batch_size = int(sample_batch_size)
        if array_backend is not None:
            self.array_backend = array_backend
        elif backend == "auto" and self.max_bond_dim < AUTO_GPU_BOND_DIM_THRESHOLD:
            # Empirical Tyrone crossover: small-bond SVD (<64) is faster on CPU due to cuSOLVER launch overhead.
            self.array_backend = resolve_array_backend(backend="numpy", device_id=None)
        else:
            self.array_backend = resolve_array_backend(backend=backend, device_id=device_id)
        self.xp = self.array_backend.xp
        self.backend_name = self.array_backend.name
        self.dtype_name = dtype
        self.complex_dtype = resolve_complex_dtype(self.xp, dtype)
        self.real_dtype = resolve_real_dtype(self.xp, dtype)

        # Keep constant 1Q/2Q gate tensors resident on `xp` (zero per-gate host-device transfers).
        self._cx_4d, self._cx_rev_4d, self._swap_4d = _build_two_qubit_gate_tensors(
            self.xp, self.complex_dtype
        )
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        self._h_mat = self.xp.asarray(
            [[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]],
            dtype=self.complex_dtype,
        )
        self._x_mat = self.xp.asarray(
            [[0.0, 1.0], [1.0, 0.0]],
            dtype=self.complex_dtype,
        )

    def evolve_circuit(
        self, circuit: QuantumCircuitIR
    ) -> tuple[list[Any], float]:
        """
        Evolve |0>^{otimes N} through all gates in `circuit` as an MPS tensor chain.
        Returns `(tensors, cumulative_truncation_error)`.
        """
        xp = self.xp
        cdtype = self.complex_dtype
        n = circuit.num_qubits
        tensors: list[Any] = []
        for _ in range(n):
            t = xp.asarray([[[1.0 + 0.0j], [0.0 + 0.0j]]], dtype=cdtype)
            tensors.append(t)

        disc_weight_sq = 0.0

        for op in circuit.ops:
            g = op.name
            if len(op.qubits) == 1:
                q = op.qubits[0]
                if g == "H":
                    mat = self._h_mat
                elif g == "X":
                    mat = self._x_mat
                else:
                    mat = _single_qubit_gate_matrix(
                        g, op.params, xp=xp, complex_dtype=cdtype
                    )
                tensors[q] = xp.einsum("sp,apb->asb", mat, tensors[q])
            elif len(op.qubits) == 2:
                u, v = op.qubits
                if g == "SWAP":
                    err_sq = self._apply_nonlocal_two_site_gate(
                        tensors, min(u, v), max(u, v), self._swap_4d
                    )
                elif g == "CX":
                    gate_4d = self._cx_4d if u < v else self._cx_rev_4d
                    err_sq = self._apply_nonlocal_two_site_gate(
                        tensors, min(u, v), max(u, v), gate_4d
                    )
                else:
                    raise ValueError(f"Unsupported 2Q gate in MPS: {g}")
                disc_weight_sq += err_sq

        return tensors, float(math.sqrt(max(disc_weight_sq, 0.0)))

    def _apply_nonlocal_two_site_gate(
        self,
        tensors: list[Any],
        left_site: int,
        right_site: int,
        gate_4d: Any,
    ) -> float:
        """
        Apply a 2-qubit gate `gate_4d[s'_L, s'_R, s_L, s_R]` between `left_site < right_site`.
        If `right_site - left_site > 1`, routes `left_site` adjacent to `right_site` via
        nearest-neighbor SWAP contractions and swaps back afterward.
        """
        u, v = left_site, right_site
        total_err_sq = 0.0

        # Swap u rightward to v - 1
        for k in range(u, v - 1):
            total_err_sq += _apply_adjacent_gate_svd(
                tensors, k, self._swap_4d, self.max_bond_dim, xp=self.xp
            )

        # Apply target gate on adjacent sites (v - 1, v)
        total_err_sq += _apply_adjacent_gate_svd(
            tensors, v - 1, gate_4d, self.max_bond_dim, xp=self.xp
        )

        # Swap back from v - 1 leftward to u
        for k in range(v - 2, u - 1, -1):
            total_err_sq += _apply_adjacent_gate_svd(
                tensors, k, self._swap_4d, self.max_bond_dim, xp=self.xp
            )

        return total_err_sq

    @staticmethod
    def evaluate_pauli_expectation(
        tensors: list[Any], pauli_map: dict[int, str]
    ) -> float:
        """
        Compute <psi_MPS| P |psi_MPS> in O(N * chi^3) time via 1D transfer-matrix
        contraction (never constructing a 2^N vector), staying resident on `xp`.
        """
        if not tensors:
            return 1.0
        xp = infer_xp(tensors[0])
        cdtype = tensors[0].dtype
        pauli_ops = _build_pauli_ops(xp, cdtype)

        env = xp.ones((1, 1), dtype=cdtype)
        for q, t_q in enumerate(tensors):
            op = pauli_ops[pauli_map.get(q, "I")]
            # Contract env[a, A] with t_op[a, s, b] and conj(t_q)[A, s, B] -> next_env[b, B]
            t_op = xp.einsum("sp,apb->asb", op, t_q)
            env = xp.einsum("aA,asb,AsB->bB", env, t_op, xp.conj(t_q))
        return float(np.real(to_numpy(env[0, 0])))

    @classmethod
    def evaluate_ising_expectation(
        cls, tensors: list[Any], ising: IsingSpinGlass
    ) -> float:
        """Compute exact <psi_MPS| H_C |psi_MPS> term-by-term via MPS contractions."""
        norm = max(cls.evaluate_pauli_expectation(tensors, {}), 1e-12)
        exp_e = float(ising.constant_offset)

        for i, h_val in ising.h_linear.items():
            exp_e += h_val * (
                cls.evaluate_pauli_expectation(tensors, {i: "Z"}) / norm
            )
        for (i, j), j_val in ising.j_quadratic.items():
            exp_e += j_val * (
                cls.evaluate_pauli_expectation(tensors, {i: "Z", j: "Z"}) / norm
            )
        for (i, j, k), k_val in ising.k_cubic.items():
            exp_e += k_val * (
                cls.evaluate_pauli_expectation(tensors, {i: "Z", j: "Z", k: "Z"})
                / norm
            )
        return exp_e

    @staticmethod
    def contract_to_statevector_for_test(tensors: list[Any]) -> np.ndarray:
        """
        Contract MPS into a full 2^N host NumPy vector (strictly for small-N unit testing of
        bond-dimension convergence against exact statevector simulation).
        """
        if not tensors:
            return np.array([1.0 + 0.0j], dtype=np.complex128)
        xp = infer_xp(tensors[0])
        curr = tensors[0]  # (1, 2, chi_1)
        for t_q in tensors[1:]:
            curr = xp.einsum("...a,asb->...sb", curr, t_q)
        return to_numpy(curr.reshape(-1))

    @staticmethod
    def sample_bitstrings(
        tensors: list[Any],
        shots: int = 256,
        seed: int = 42,
        batch_size: int = 256,
    ) -> dict[str, int]:
        """
        Sample bitstrings from the MPS in O(shots * N * chi^3) time using exact
        right-environment Gram matrices and vectorized batched conditional
        chain-rule probabilities P(x_q | x_0, ..., x_{q-1}) — zero 2^N enumeration!
        """
        if shots <= 0:
            return {}
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        n = len(tensors)
        if n == 0:
            return {"": shots}

        xp = infer_xp(tensors[0])
        cdtype = tensors[0].dtype
        rdtype = _real_dtype_for_complex(xp, cdtype)

        # Precompute right-to-left environment Gram matrices R[q] of shape (chi_q, chi_q) on `xp`.
        right_envs: list[Any] = [
            xp.ones((1, 1), dtype=cdtype) for _ in range(n + 1)
        ]
        for q in range(n - 1, -1, -1):
            t_q = tensors[q]
            right_envs[q] = xp.einsum(
                "asb,bB,AsB->aA", t_q, right_envs[q + 1], xp.conj(t_q)
            )

        rng = np.random.default_rng(seed)
        counts: dict[str, int] = {}
        remaining = int(shots)

        while remaining > 0:
            b_sz = min(batch_size, remaining)
            remaining -= b_sz

            # Generate uniform draws deterministically on host and transfer once per batch.
            u_host = rng.random((b_sz, n))
            u_batch = xp.asarray(u_host, dtype=rdtype)

            left_vecs = xp.ones((b_sz, 1), dtype=cdtype)
            batch_bits: list[Any] = []

            for q in range(n):
                t_q = tensors[q]
                r_env = right_envs[q + 1]

                # Conditional unnormalized boundary vectors for s in {0, 1}: shape (B, chi_R)
                v0 = left_vecs @ t_q[:, 0, :]
                v1 = left_vecs @ t_q[:, 1, :]

                # Conditional probabilities w_s[b] = Re(v_s[b] @ R[q+1] @ conj(v_s[b]))
                w0 = xp.real(xp.sum((v0 @ r_env) * xp.conj(v0), axis=1))
                w1 = xp.real(xp.sum((v1 @ r_env) * xp.conj(v1), axis=1))
                w0 = xp.maximum(w0, 0.0)
                w1 = xp.maximum(w1, 0.0)

                total_w = xp.maximum(w0 + w1, 1e-15)
                p0 = xp.clip(w0 / total_w, 0.0, 1.0)

                choose_zero = u_batch[:, q] < p0
                batch_bits.append(xp.where(choose_zero, 0, 1))

                chosen_v = xp.where(choose_zero[:, None], v0, v1)
                chosen_w = xp.where(choose_zero, w0, w1)
                norm_v = xp.maximum(xp.sqrt(xp.maximum(chosen_w, 1e-15)), 1e-15)
                left_vecs = chosen_v / norm_v[:, None]

            bits_np = to_numpy(xp.stack(batch_bits, axis=1)).astype(
                np.uint8, copy=False
            )
            unique_rows, row_counts = np.unique(
                bits_np, axis=0, return_counts=True
            )
            ascii_rows = unique_rows + np.uint8(48)
            for row, cnt in zip(ascii_rows, row_counts, strict=True):
                bstr = row.tobytes().decode("ascii")
                counts[bstr] = counts.get(bstr, 0) + int(cnt)

        return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))

    def solve(self, ising: IsingSpinGlass) -> MPSResult:
        """
        Compile `ising` to a Paulihedral-canceled `QuantumCircuitIR`, evolve on the
        MPS tensor network, evaluate <H_C> via tensor contractions, and sample shots
        via batched conditional chain-rule probabilities.
        """
        from pravaha_q.compiler.paulihedral_router import (
            compile_paulihedral_schedule,
        )

        n = ising.num_qubits
        report = compile_paulihedral_schedule(
            ising,
            topology="all_to_all",
            include_counterdiabatic=True,
            cost_gamma=0.48,
            mixer_beta=0.32,
        )
        assert report.optimized_ir is not None

        tensors, trunc_err = self.evolve_circuit(report.optimized_ir)
        achieved_chi = max(max(t.shape[0], t.shape[2]) for t in tensors)

        exp_e = self.evaluate_ising_expectation(tensors, ising)
        counts = self.sample_bitstrings(
            tensors,
            shots=self.shots,
            seed=self.seed,
            batch_size=self.sample_batch_size,
        )

        # Evaluate sampled bitstrings using O(|E| + |T|) polynomial evaluation (never 2^N)
        best_bstr = min(counts.keys(), key=ising.evaluate_bitstring)
        best_e = ising.evaluate_bitstring(best_bstr)

        total_s = max(sum(counts.values()), 1)
        prob_dict = {
            k: round(v / total_s, 5) for k, v in list(counts.items())[:10]
        }

        return MPSResult(
            num_qubits=n,
            max_bond_dimension=self.max_bond_dim,
            achieved_max_bond=achieved_chi,
            truncation_error=round(trunc_err, 8),
            best_bitstring=best_bstr,
            best_energy=round(best_e, 6),
            expectation_energy=round(exp_e, 6),
            bitstring_counts=counts,
            bitstring_probabilities=prob_dict,
            backend_used=self.backend_name,
            dtype_used=self.dtype_name,
        )


def _single_qubit_gate_matrix(
    name: str,
    params: tuple[float, ...],
    xp: Any = np,
    complex_dtype: Any = None,
) -> Any:
    cdtype = complex_dtype if complex_dtype is not None else xp.complex128
    if name == "H":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        return xp.asarray(
            [[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=cdtype
        )
    if name == "X":
        return xp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=cdtype)
    angle = float(params[0]) if params else 0.0
    if name == "RX":
        c = math.cos(angle / 2.0)
        s = -1.0j * math.sin(angle / 2.0)
        return xp.asarray([[c, s], [s, c]], dtype=cdtype)
    if name == "RY":
        c = math.cos(angle / 2.0)
        s = math.sin(angle / 2.0)
        return xp.asarray([[c, -s], [s, c]], dtype=cdtype)
    if name == "RZ":
        e0 = complex(math.cos(0.5 * angle), -math.sin(0.5 * angle))
        e1 = complex(math.cos(0.5 * angle), math.sin(0.5 * angle))
        return xp.asarray([[e0, 0.0], [0.0, e1]], dtype=cdtype)
    raise ValueError(f"Unknown 1Q gate: {name}")


def _apply_adjacent_gate_svd(
    tensors: list[Any],
    site_u: int,
    gate_4d: Any,
    max_bond: int,
    xp: Any | None = None,
) -> float:
    """
    Apply a 2-site gate `gate_4d[s'_u, s'_{u+1}, s_u, s_{u+1}]` to adjacent MPS
    tensors `(site_u, site_u + 1)` and truncate bond dimension to `max_bond` via SVD.
    Returns the relative discarded spectral weight squared `sum_{k >= chi} sigma_k^2 / sum sigma^2`.
    """
    t_u = tensors[site_u]
    t_v = tensors[site_u + 1]
    backend_xp = xp if xp is not None else infer_xp(t_u)
    alpha_dim = t_u.shape[0]
    beta_dim = t_v.shape[2]

    # Contract shared bond: theta[alpha, s_u, s_v, beta]
    theta = backend_xp.einsum("asb,btc->astc", t_u, t_v)
    # Apply 2-qubit gate: gated[alpha, s'_u, s'_v, beta]
    gated = backend_xp.einsum("PQst,astc->aPQc", gate_4d, theta)

    mat = gated.reshape(alpha_dim * 2, 2 * beta_dim)
    u_mat, s_vals, vh_mat = backend_xp.linalg.svd(mat, full_matrices=False)

    num_sv = int(s_vals.shape[0])
    if num_sv <= max_bond:
        tensors[site_u] = u_mat.reshape(alpha_dim, 2, num_sv)
        tensors[site_u + 1] = (s_vals[:, None] * vh_mat).reshape(
            num_sv, 2, beta_dim
        )
        return 0.0

    norm_sq = float(to_numpy(backend_xp.sum(s_vals * s_vals)))
    chi = max_bond
    discarded_sq = float(
        to_numpy(backend_xp.sum(s_vals[chi:] * s_vals[chi:]))
    ) / max(norm_sq, 1e-15)

    u_trunc = u_mat[:, :chi]
    s_trunc = s_vals[:chi]
    vh_trunc = vh_mat[:chi, :]

    # Preserve local Frobenius norm sqrt(norm_sq) of theta after truncation
    ret_sq = float(to_numpy(backend_xp.sum(s_trunc * s_trunc)))
    if ret_sq > 1e-15:
        scale_factor = math.sqrt(norm_sq / ret_sq)
        s_trunc = s_trunc * scale_factor

    tensors[site_u] = u_trunc.reshape(alpha_dim, 2, chi)
    tensors[site_u + 1] = (s_trunc[:, None] * vh_trunc).reshape(
        chi, 2, beta_dim
    )
    return discarded_sq
