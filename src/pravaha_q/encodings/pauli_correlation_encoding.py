"""
Multistage Pauli Correlation Encoding (PCE) for Sub-Linear Qubit Compression
============================================================================
Encodes N binary decision variables onto n << N physical qubits by mapping each
variable m in {0, ..., N-1} to the expectation value of a distinct k-body Pauli
correlator Pi_m in {I, X, Y, Z}^{otimes n}:

    z_tilde_m(theta) = tanh(alpha_s * <psi(theta)| Pi_m |psi(theta)>)

Includes:
  - Exact reverse-mode adjoint gradient `compute_stage_loss_and_grad` through the
    2^n brickwall RY/RZ/CX ansatz and Pauli correlators (matching central finite
    differences to <= 1e-6).
  - Default `L-BFGS-B` (`jac=True`) multi-restart optimizer with full N-variable
    greedy 1-opt coordinate polish (up to 2 passes), plus warning-free `COBYLA`
    option (`maxiter >= max(stage.max_steps, 4 * num_params + 40)`).
  - `evaluate_pauli_string_matrix_oracle` for exact verification against explicit
    2^n x 2^n Kronecker matrix multiplication.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from pravaha_q.domain.exceptions import QubitCompressionCapacityError
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass

PCEOptimizerName = Literal["l-bfgs-b", "cobyla"]
_VALID_OPTIMIZERS = frozenset({"l-bfgs-b", "cobyla"})

_PAULI_MATRICES: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


@dataclass(frozen=True)
class PCECurriculumStage:
    """Hyperparameters for a single curriculum annealing stage in Multistage PCE."""

    stage_id: int
    alpha_slope: float
    beta_reg: float
    max_steps: int = 25


@dataclass(frozen=True)
class PCEResult:
    """Telemetry and decoded solution returned by Multistage PCE."""

    num_variables: int
    num_qubits_used: int
    compression_ratio: float
    best_bitstring: str
    best_energy: float
    correlator_strings: list[str]
    final_correlator_expectations: list[float]
    loss_history: list[float] = field(default_factory=list)
    optimal_angles: list[float] = field(default_factory=list)


def generate_pauli_correlator_basis(
    num_qubits: int,
    num_variables: int,
    max_body_k: int = 3,
) -> list[tuple[tuple[int, str], ...]]:
    """
    Generate `num_variables` distinct k-body Pauli observables (1 <= k <= max_body_k)
    over `num_qubits` physical qubits.
    """
    basis: list[tuple[tuple[int, str], ...]] = []

    for k in range(2, max_body_k + 1):
        for pauli_char in ("Z", "X", "Y"):
            for sites in combinations(range(num_qubits), k):
                basis.append(tuple((q, pauli_char) for q in sites))
                if len(basis) >= num_variables:
                    return basis

    for pauli_char in ("Z", "X", "Y"):
        for q in range(num_qubits):
            basis.append(((q, pauli_char),))
            if len(basis) >= num_variables:
                return basis

    for q1, q2 in combinations(range(num_qubits), 2):
        for p1, p2 in (
            ("Z", "X"),
            ("X", "Z"),
            ("Z", "Y"),
            ("Y", "Z"),
            ("X", "Y"),
            ("Y", "X"),
        ):
            basis.append(((q1, p1), (q2, p2)))
            if len(basis) >= num_variables:
                return basis

    raise QubitCompressionCapacityError(
        f"Cannot encode N={num_variables} variables onto n={num_qubits} qubits "
        f"with max_body_k={max_body_k} (max capacity generated={len(basis)})."
    )


def format_correlator_string(
    correlator: tuple[tuple[int, str], ...], num_qubits: int
) -> str:
    """Format sparse correlator tuple into a dense Pauli string like 'IZZIIZ'."""
    chars = ["I"] * num_qubits
    for q, p in correlator:
        chars[q] = p
    return "".join(chars)


def evaluate_pauli_string_matrix_oracle(
    state: np.ndarray,
    correlator: tuple[tuple[int, str], ...] | str,
    num_qubits: int,
) -> float:
    """
    Reference Matrix Oracle: Compute <psi| P |psi> by constructing the explicit
    2^n x 2^n Kronecker product matrix P = bigotimes_{q=0}^{n-1} sigma_{q}.
    """
    if isinstance(correlator, str):
        pauli_str = correlator
    else:
        pauli_str = format_correlator_string(correlator, num_qubits)

    op_mat = _PAULI_MATRICES[pauli_str[0]]
    for ch in pauli_str[1:]:
        op_mat = np.kron(op_mat, _PAULI_MATRICES[ch])

    exp_val = np.vdot(state, op_mat @ state)
    return float(np.real(exp_val))


def compute_stage_loss_and_grad(
    params: np.ndarray,
    num_qubits: int,
    layers: int,
    masks: list[tuple[int, np.ndarray]],
    ising: IsingSpinGlass,
    alpha: float,
    beta: float,
    scale: float,
) -> tuple[float, np.ndarray]:
    """
    Compute exact stage objective value and analytical gradient w.r.t. `params`
    via reverse-mode adjoint backpropagation through the 2^n brickwall RY/RZ/CX
    ansatz and Pauli correlator expectations.
    """
    n = num_qubits
    state = MultistagePCEEncoder._simulate_brickwall_ansatz(params, n, layers)
    dim = state.shape[0]
    indices = np.arange(dim, dtype=np.uint32)
    conj_state = np.conj(state)

    num_vars = len(masks)
    exp_vals = np.empty(num_vars, dtype=np.float64)
    acted_states: list[np.ndarray] = []
    for m_idx, (flip_mask, phase) in enumerate(masks):
        ket_acted = phase * (state if flip_mask == 0 else state[indices ^ flip_mask])
        acted_states.append(ket_acted)
        exp_vals[m_idx] = float(np.real(np.sum(conj_state * ket_acted)))

    z_tilde = np.tanh(alpha * exp_vals)
    e_relaxed, d_e_dz = _evaluate_relaxed_ising_and_grad(ising, z_tilde)
    loss = (e_relaxed / scale) + beta * float(np.mean(1.0 - z_tilde**2))

    # Chain rule: dL/de_m = (dL/dz_m) * alpha * (1 - z_m^2)
    d_loss_dz = (d_e_dz / scale) - (2.0 * beta / max(num_vars, 1)) * z_tilde
    weights_e = d_loss_dz * alpha * (1.0 - z_tilde**2)

    # Initial adjoint state |lambda> = sum_m (dL/de_m) * Pi_m |psi>
    lam_flat = np.zeros(dim, dtype=np.complex128)
    for m_idx, w_m in enumerate(weights_e):
        if w_m != 0.0:
            lam_flat += float(w_m) * acted_states[m_idx]

    psi = state.reshape((2,) * n)
    lam = lam_flat.reshape((2,) * n)
    grad = np.zeros(2 * n * layers, dtype=np.float64)

    # Reverse-mode adjoint sweep through layers and gates (exact unitary uncomputation).
    for layer in range(layers - 1, -1, -1):
        if n > 2:
            psi = _apply_cnot_tensor(psi, n - 1, 0, n)
            lam = _apply_cnot_tensor(lam, n - 1, 0, n)
        offset = layer % 2
        for q in reversed(range(offset, n - 1, 2)):
            psi = _apply_cnot_tensor(psi, q, q + 1, n)
            lam = _apply_cnot_tensor(lam, q, q + 1, n)

        for q in range(n - 1, -1, -1):
            p_idx = 2 * (layer * n + q)
            ry_angle = float(params[p_idx])
            rz_angle = float(params[p_idx + 1])

            # Gradient w.r.t. RZ(rz_angle): d/dtheta RZ(theta) = (-i/2) Z RZ(theta)
            # 2 * Re(<lam | (-i/2) Z_q | psi>) = Im(<lam | Z_q | psi>)
            z_psi = _apply_pauli_z_axis(psi, q)
            grad[p_idx + 1] = float(np.imag(np.vdot(lam, z_psi)))

            # Uncompute RZ(rz_angle) -> apply RZ(-rz_angle) to both psi and lam
            psi = _apply_rz_axis(psi, q, -rz_angle)
            lam = _apply_rz_axis(lam, q, -rz_angle)

            # Gradient w.r.t. RY(ry_angle): d/dtheta RY(theta) = (-i/2) Y RY(theta)
            # 2 * Re(<lam | (-i/2) Y_q | psi>) = Im(<lam | Y_q | psi>)
            y_psi = _apply_pauli_y_axis(psi, q)
            grad[p_idx] = float(np.imag(np.vdot(lam, y_psi)))

            # Uncompute RY(ry_angle) -> apply RY(-ry_angle) to both psi and lam
            if layer > 0 or q > 0:
                psi = _apply_ry_axis(psi, q, -ry_angle)
                lam = _apply_ry_axis(lam, q, -ry_angle)

    return float(loss), grad


class MultistagePCEEncoder:
    """
    Executes Multistage Pauli Correlation Encoding on an IsingSpinGlass of N variables
    compressed onto n << N qubits.
    """

    def __init__(
        self,
        num_qubits: int = 6,
        ansatz_layers: int = 3,
        max_body_k: int = 3,
        stages: tuple[PCECurriculumStage, ...] | None = None,
        seed: int = 42,
        optimizer: PCEOptimizerName = "l-bfgs-b",
        num_restarts: int = 2,
    ) -> None:
        if optimizer not in _VALID_OPTIMIZERS:
            raise ValueError(
                f"Unsupported PCE optimizer {optimizer!r}. Expected 'l-bfgs-b' or 'cobyla'."
            )
        if num_restarts < 1:
            raise ValueError(f"num_restarts must be >= 1, got {num_restarts}.")
        self.num_qubits = num_qubits
        self.ansatz_layers = ansatz_layers
        self.max_body_k = max_body_k
        self.stages = stages or (
            PCECurriculumStage(stage_id=1, alpha_slope=1.5, beta_reg=0.08, max_steps=25),
            PCECurriculumStage(stage_id=2, alpha_slope=3.5, beta_reg=0.20, max_steps=25),
            PCECurriculumStage(stage_id=3, alpha_slope=7.5, beta_reg=0.45, max_steps=20),
        )
        self.seed = seed
        self.optimizer: PCEOptimizerName = optimizer
        self.num_restarts = int(num_restarts)

    @staticmethod
    def compute_stage_loss_and_grad(
        params: np.ndarray,
        num_qubits: int,
        layers: int,
        masks: list[tuple[int, np.ndarray]],
        ising: IsingSpinGlass,
        alpha: float,
        beta: float,
        scale: float,
    ) -> tuple[float, np.ndarray]:
        """Static wrapper around reverse-mode adjoint `compute_stage_loss_and_grad`."""
        return compute_stage_loss_and_grad(
            params=params,
            num_qubits=num_qubits,
            layers=layers,
            masks=masks,
            ising=ising,
            alpha=alpha,
            beta=beta,
            scale=scale,
        )

    def solve(self, ising: IsingSpinGlass) -> PCEResult:
        """Compress and solve an N-variable IsingSpinGlass on self.num_qubits qubits."""
        num_vars = ising.num_qubits
        n = self.num_qubits
        correlators = generate_pauli_correlator_basis(
            num_qubits=n, num_variables=num_vars, max_body_k=self.max_body_k
        )
        masks = [self._compile_pauli_mask(corr, n) for corr in correlators]

        num_params = 2 * n * self.ansatz_layers
        rng = np.random.default_rng(self.seed)
        scale = max(ising.spectral_scale, 1.0)

        best_energy = float("inf")
        best_bits: list[int] = [0] * num_vars
        best_exps = np.zeros(num_vars, dtype=np.float64)
        best_theta = np.zeros(num_params, dtype=np.float64)
        best_loss_history: list[float] = []

        for _restart in range(self.num_restarts):
            theta = rng.uniform(-0.4, 0.4, size=num_params)
            loss_history: list[float] = []

            for stage in self.stages:
                alpha = stage.alpha_slope
                beta = stage.beta_reg

                if self.optimizer == "l-bfgs-b":
                    maxiter = max(int(stage.max_steps), 40)

                    def objective_with_grad(
                        params: np.ndarray,
                        _a: float = alpha,
                        _b: float = beta,
                        _hist: list[float] = loss_history,
                    ) -> tuple[float, np.ndarray]:
                        val, grad = compute_stage_loss_and_grad(
                            params=params,
                            num_qubits=n,
                            layers=self.ansatz_layers,
                            masks=masks,
                            ising=ising,
                            alpha=_a,
                            beta=_b,
                            scale=scale,
                        )
                        _hist.append(float(val * scale))
                        return val, grad

                    res = minimize(
                        objective_with_grad,
                        theta,
                        method="L-BFGS-B",
                        jac=True,
                        options={"maxiter": maxiter, "ftol": 1e-9},
                    )
                else:
                    # Enforce COBYLA budget >= 4 * num_params + 40 (strictly > num_params + 2).
                    maxiter = max(int(stage.max_steps), 4 * num_params + 40)

                    def objective_only(
                        params: np.ndarray,
                        _a: float = alpha,
                        _b: float = beta,
                        _hist: list[float] = loss_history,
                    ) -> float:
                        state = self._simulate_brickwall_ansatz(
                            params, n, self.ansatz_layers
                        )
                        exp_vals = self._evaluate_all_correlators(state, masks)
                        z_tilde = np.tanh(_a * exp_vals)
                        e_relaxed = self._evaluate_relaxed_ising(ising, z_tilde) / scale
                        sign_reg = _b * float(np.mean(1.0 - z_tilde**2))
                        val = e_relaxed + sign_reg
                        _hist.append(float(val * scale))
                        return val

                    res = minimize(
                        objective_only,
                        theta,
                        method="COBYLA",
                        options={"maxiter": maxiter, "rhobeg": 0.35},
                    )
                theta = np.asarray(res.x, dtype=np.float64)

            final_state = self._simulate_brickwall_ansatz(
                theta, n, self.ansatz_layers
            )
            final_exps = self._evaluate_all_correlators(final_state, masks)

            spins_hard = [1 if val >= 0.0 else -1 for val in final_exps]
            cand_bits = [(1 - s) // 2 for s in spins_hard]
            cand_energy = self._polish_1opt_full_sweep(ising, cand_bits, final_exps)

            if cand_energy < best_energy:
                best_energy = cand_energy
                best_bits = cand_bits
                best_exps = final_exps
                best_theta = theta
                best_loss_history = loss_history

        best_bitstring = "".join(str(b) for b in best_bits)
        corr_strs = [format_correlator_string(c, n) for c in correlators]

        return PCEResult(
            num_variables=num_vars,
            num_qubits_used=n,
            compression_ratio=round(num_vars / max(n, 1), 3),
            best_bitstring=best_bitstring,
            best_energy=float(best_energy),
            correlator_strings=corr_strs,
            final_correlator_expectations=[round(float(x), 5) for x in best_exps],
            loss_history=best_loss_history,
            optimal_angles=[round(float(a), 5) for a in best_theta],
        )

    @staticmethod
    def _polish_1opt_full_sweep(
        ising: IsingSpinGlass,
        bits: list[int],
        correlator_exps: np.ndarray,
        max_passes: int = 2,
    ) -> float:
        """
        Full N-variable greedy 1-opt coordinate polish ordered by ascending
        correlator confidence |<Pi_m>| (up to `max_passes` passes), followed by
        one coupled 2-opt swap pass over mutually exclusive (J_ij > 0) opposite-bit
        pairs to escape one-hot/cardinality local minima. Mutates `bits` in place
        and returns the polished Ising energy.
        """
        best_energy = float(ising.evaluate_bitstring(bits))
        order = [int(idx) for idx in np.argsort(np.abs(correlator_exps))]
        for _ in range(max_passes):
            improved = False
            for idx in order:
                bits[idx] ^= 1
                cand_e = float(ising.evaluate_bitstring(bits))
                if cand_e < best_energy - 1e-12:
                    best_energy = cand_e
                    improved = True
                else:
                    bits[idx] ^= 1
            if not improved:
                break

        # Coupled 2-opt swap pass over positively coupled (antiferromagnetic) pairs
        for (i, j), w in ising.j_quadratic.items():
            if w <= 0.0 or bits[i] == bits[j]:
                continue
            bits[i] ^= 1
            bits[j] ^= 1
            cand_e = float(ising.evaluate_bitstring(bits))
            if cand_e < best_energy - 1e-12:
                best_energy = cand_e
            else:
                bits[i] ^= 1
                bits[j] ^= 1

        return best_energy

    @staticmethod
    def _simulate_brickwall_ansatz(
        params: np.ndarray, num_qubits: int, layers: int
    ) -> np.ndarray:
        """Simulate a hardware-efficient Ry-Rz + CNOT brickwall ansatz on n qubits."""
        state = np.zeros(1 << num_qubits, dtype=np.complex128)
        state[0] = 1.0 + 0.0j
        psi = state.reshape((2,) * num_qubits)

        p_idx = 0
        for layer in range(layers):
            for q in range(num_qubits):
                ry_angle = float(params[p_idx])
                rz_angle = float(params[p_idx + 1])
                p_idx += 2

                psi = _apply_ry_axis(psi, q, ry_angle)
                psi = _apply_rz_axis(psi, q, rz_angle)

            offset = layer % 2
            for q in range(offset, num_qubits - 1, 2):
                psi = _apply_cnot_tensor(psi, q, q + 1, num_qubits)
            if num_qubits > 2:
                psi = _apply_cnot_tensor(psi, num_qubits - 1, 0, num_qubits)

        return psi.reshape(-1)

    @staticmethod
    def _compile_pauli_mask(
        correlator: tuple[tuple[int, str], ...], num_qubits: int
    ) -> tuple[int, np.ndarray]:
        """
        Precompute bit-flip mask and exact row phase vector for <psi| Pi_m |psi>.
        For row index x (where (Pi_m |psi>)_x = phase[x] * psi_{x ^ flip_mask}):
          - Z: <x_q| Z |x_q> = +1 if x_q == 0 else -1
          - X: <x_q| X |x_q ^ 1> = +1
          - Y: <0| Y |1> = -i  (when row bit x_q == 0)
               <1| Y |0> = +i  (when row bit x_q == 1)
        """
        dim = 1 << num_qubits
        indices = np.arange(dim, dtype=np.uint32)
        flip_mask = 0
        phase = np.ones(dim, dtype=np.complex128)

        for q, p in correlator:
            bit_pos = num_qubits - 1 - q
            row_bit = (indices >> bit_pos) & 1
            if p == "Z":
                phase *= np.where(row_bit == 0, 1.0, -1.0)
            elif p == "X":
                flip_mask |= 1 << bit_pos
            elif p == "Y":
                flip_mask |= 1 << bit_pos
                phase *= np.where(row_bit == 0, -1.0j, 1.0j)

        return flip_mask, phase

    @staticmethod
    def _evaluate_all_correlators(
        state: np.ndarray, masks: list[tuple[int, np.ndarray]]
    ) -> np.ndarray:
        """Compute exact <psi| Pi_m |psi> for all m in 1..N."""
        dim = state.shape[0]
        indices = np.arange(dim, dtype=np.uint32)
        conj_state = np.conj(state)
        out = np.empty(len(masks), dtype=np.float64)
        for m_idx, (flip_mask, phase) in enumerate(masks):
            ket_acted = phase * (state if flip_mask == 0 else state[indices ^ flip_mask])
            out[m_idx] = float(np.real(np.sum(conj_state * ket_acted)))
        return out

    @staticmethod
    def _evaluate_relaxed_ising(ising: IsingSpinGlass, z_tilde: np.ndarray) -> float:
        e, _ = _evaluate_relaxed_ising_and_grad(ising, z_tilde)
        return e


def _evaluate_relaxed_ising_and_grad(
    ising: IsingSpinGlass, z_tilde: np.ndarray
) -> tuple[float, np.ndarray]:
    """Evaluate relaxed Ising energy E(z_tilde) and its exact gradient dE/dz_tilde."""
    e = float(ising.constant_offset)
    grad = np.zeros_like(z_tilde, dtype=np.float64)
    for i, h_val in ising.h_linear.items():
        e += h_val * float(z_tilde[i])
        grad[i] += h_val
    for (i, j), j_val in ising.j_quadratic.items():
        zi = float(z_tilde[i])
        zj = float(z_tilde[j])
        e += j_val * zi * zj
        grad[i] += j_val * zj
        grad[j] += j_val * zi
    for (i, j, k), k_val in ising.k_cubic.items():
        zi = float(z_tilde[i])
        zj = float(z_tilde[j])
        zk = float(z_tilde[k])
        e += k_val * zi * zj * zk
        grad[i] += k_val * zj * zk
        grad[j] += k_val * zi * zk
        grad[k] += k_val * zi * zj
    return e, grad


def _apply_ry_axis(psi: np.ndarray, qubit: int, angle: float) -> np.ndarray:
    c_y = math.cos(angle / 2.0)
    s_y = math.sin(angle / 2.0)
    ry_mat = np.array([[c_y, -s_y], [s_y, c_y]], dtype=np.complex128)
    out = np.tensordot(ry_mat, psi, axes=([1], [qubit]))
    return np.moveaxis(out, 0, qubit)


def _apply_rz_axis(psi: np.ndarray, qubit: int, angle: float) -> np.ndarray:
    e_m = complex(math.cos(0.5 * angle), -math.sin(0.5 * angle))
    e_p = complex(math.cos(0.5 * angle), math.sin(0.5 * angle))
    rz_vec = np.array([e_m, e_p], dtype=np.complex128)
    shape = [1] * psi.ndim
    shape[qubit] = 2
    return np.asarray(psi * rz_vec.reshape(shape), dtype=np.complex128)


def _apply_pauli_z_axis(psi: np.ndarray, qubit: int) -> np.ndarray:
    z_vec = np.array([1.0, -1.0], dtype=np.complex128)
    shape = [1] * psi.ndim
    shape[qubit] = 2
    return np.asarray(psi * z_vec.reshape(shape), dtype=np.complex128)


def _apply_pauli_y_axis(psi: np.ndarray, qubit: int) -> np.ndarray:
    out = np.tensordot(_PAULI_MATRICES["Y"], psi, axes=([1], [qubit]))
    return np.moveaxis(out, 0, qubit)


def _apply_cnot_tensor(
    psi: np.ndarray, control: int, target: int, num_qubits: int
) -> np.ndarray:
    out = psi.copy()
    idx_ctrl_1: list[int | slice] = [slice(None)] * num_qubits
    idx_ctrl_1[control] = 1

    idx_flipped = list(idx_ctrl_1)
    idx_flipped[target] = slice(None, None, -1)

    out[tuple(idx_ctrl_1)] = psi[tuple(idx_flipped)]
    return out
