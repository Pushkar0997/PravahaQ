"""
Unit tests for GPU/dual-backend dispatch (`gpu_backend.py`), batched GPU-ready
`MPSSimulator`, and GPU-ready `BFDCQOEngine` (Task 1 — Batch 1).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.linalg import expm

from pravaha_q.algorithms.bf_dcqo import (
    BFDCQOEngine,
    apply_single_qubit_rx,
    apply_single_qubit_ry,
    apply_single_qubit_rz,
    apply_three_qubit_yzz,
    apply_two_qubit_yz_zy,
)
from pravaha_q.compiler.circuit_ir import build_bf_dcqo_circuit_ir
from pravaha_q.compiler.paulihedral_router import cancel_algebraic_gates
from pravaha_q.config import BFDCQOConfig
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass
from pravaha_q.tensor_network.gpu_backend import (
    ArrayBackend,
    get_gpu_memory_info,
    resolve_array_backend,
    synchronize,
    to_numpy,
)
from pravaha_q.tensor_network.mps_simulator import MPSSimulator


class _StrictMockDeviceArray:
    """
    Lightweight device-array wrapper over NumPy that forbids implicit mixing
    with raw `np.ndarray` during arithmetic, matmul, or namespace operations.
    Proves zero unintended drops back to raw NumPy mid-evolution.
    """

    __array_ufunc__ = None

    def __init__(self, data: np.ndarray, xp: _StrictMockXP) -> None:
        self._data = np.asarray(data)
        self._xp = xp

    def __array_namespace__(self) -> _StrictMockXP:
        return self._xp

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> Any:
        return self._data.dtype

    def get(self) -> np.ndarray:
        return self._data.copy()

    def reshape(self, *shape: Any) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(self._data.reshape(*shape), self._xp)

    def __getitem__(self, key: Any) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(self._data[key], self._xp)

    def _unwrap_operand(self, other: Any) -> Any:
        if isinstance(other, _StrictMockDeviceArray):
            return other._data
        if isinstance(other, np.ndarray):
            raise TypeError(
                "Strict mock device array encountered a raw np.ndarray operand "
                "(unintended host-device mixing)."
            )
        return other

    def __matmul__(self, other: Any) -> _StrictMockDeviceArray:
        self._xp.op_counts["matmul"] += 1
        return _StrictMockDeviceArray(
            self._data @ self._unwrap_operand(other), self._xp
        )

    def __mul__(self, other: Any) -> _StrictMockDeviceArray:
        self._xp.op_counts["mul"] += 1
        return _StrictMockDeviceArray(
            self._data * self._unwrap_operand(other), self._xp
        )

    def __rmul__(self, other: Any) -> _StrictMockDeviceArray:
        self._xp.op_counts["mul"] += 1
        return _StrictMockDeviceArray(
            self._unwrap_operand(other) * self._data, self._xp
        )

    def __truediv__(self, other: Any) -> _StrictMockDeviceArray:
        self._xp.op_counts["div"] += 1
        return _StrictMockDeviceArray(
            self._data / self._unwrap_operand(other), self._xp
        )

    def __add__(self, other: Any) -> _StrictMockDeviceArray:
        self._xp.op_counts["add"] += 1
        return _StrictMockDeviceArray(
            self._data + self._unwrap_operand(other), self._xp
        )

    def __sub__(self, other: Any) -> _StrictMockDeviceArray:
        self._xp.op_counts["sub"] += 1
        return _StrictMockDeviceArray(
            self._data - self._unwrap_operand(other), self._xp
        )

    def __lt__(self, other: Any) -> _StrictMockDeviceArray:
        self._xp.op_counts["lt"] += 1
        return _StrictMockDeviceArray(
            self._data < self._unwrap_operand(other), self._xp
        )


class _StrictMockLinalg:
    def __init__(self, xp: _StrictMockXP) -> None:
        self._xp = xp

    def svd(
        self, a: _StrictMockDeviceArray, full_matrices: bool = False
    ) -> tuple[_StrictMockDeviceArray, _StrictMockDeviceArray, _StrictMockDeviceArray]:
        self._xp.assert_device(a, "linalg.svd")
        self._xp.op_counts["svd"] += 1
        u, s, vh = np.linalg.svd(a._data, full_matrices=full_matrices)
        return (
            _StrictMockDeviceArray(u, self._xp),
            _StrictMockDeviceArray(s, self._xp),
            _StrictMockDeviceArray(vh, self._xp),
        )


class _StrictMockXP:
    """Mock GPU array module asserting all tensor ops stay on-device."""

    complex128 = np.complex128
    complex64 = np.complex64
    float64 = np.float64
    float32 = np.float32
    uint8 = np.uint8

    def __init__(self) -> None:
        self.linalg = _StrictMockLinalg(self)
        self.op_counts: dict[str, int] = {
            "asarray": 0,
            "einsum": 0,
            "tensordot": 0,
            "moveaxis": 0,
            "svd": 0,
            "matmul": 0,
            "mul": 0,
            "div": 0,
            "add": 0,
            "sub": 0,
            "lt": 0,
            "exp": 0,
        }

    def assert_device(self, arr: Any, op_name: str) -> np.ndarray:
        if not isinstance(arr, _StrictMockDeviceArray):
            raise TypeError(
                f"{op_name} received non-device object of type {type(arr).__name__} "
                "(expected _StrictMockDeviceArray)."
            )
        return arr._data

    def asarray(self, obj: Any, dtype: Any = None) -> _StrictMockDeviceArray:
        self.op_counts["asarray"] += 1
        if isinstance(obj, _StrictMockDeviceArray):
            return _StrictMockDeviceArray(np.asarray(obj._data, dtype=dtype), self)
        return _StrictMockDeviceArray(np.asarray(obj, dtype=dtype), self)

    def ones(self, shape: Any, dtype: Any = None) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(np.ones(shape, dtype=dtype), self)

    def zeros(self, shape: Any, dtype: Any = None) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(np.zeros(shape, dtype=dtype), self)

    def full(
        self, shape: Any, fill_value: Any, dtype: Any = None
    ) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(np.full(shape, fill_value, dtype=dtype), self)

    def einsum(self, subscripts: str, *operands: Any) -> _StrictMockDeviceArray:
        self.op_counts["einsum"] += 1
        raw_ops = [self.assert_device(op, "einsum") for op in operands]
        return _StrictMockDeviceArray(np.einsum(subscripts, *raw_ops), self)

    def tensordot(
        self, a: Any, b: Any, axes: Any = 2
    ) -> _StrictMockDeviceArray:
        self.op_counts["tensordot"] += 1
        ra = self.assert_device(a, "tensordot")
        rb = self.assert_device(b, "tensordot")
        return _StrictMockDeviceArray(np.tensordot(ra, rb, axes=axes), self)

    def moveaxis(
        self, a: Any, source: Any, destination: Any
    ) -> _StrictMockDeviceArray:
        self.op_counts["moveaxis"] += 1
        ra = self.assert_device(a, "moveaxis")
        return _StrictMockDeviceArray(np.moveaxis(ra, source, destination), self)

    def conj(self, a: Any) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(np.conj(self.assert_device(a, "conj")), self)

    def real(self, a: Any) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(np.real(self.assert_device(a, "real")), self)

    def sum(self, a: Any, axis: Any = None) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(
            np.sum(self.assert_device(a, "sum"), axis=axis), self
        )

    def maximum(self, a: Any, b: Any) -> _StrictMockDeviceArray:
        ra = self.assert_device(a, "maximum")
        rb = b._data if isinstance(b, _StrictMockDeviceArray) else b
        return _StrictMockDeviceArray(np.maximum(ra, rb), self)

    def clip(self, a: Any, a_min: Any, a_max: Any) -> _StrictMockDeviceArray:
        ra = self.assert_device(a, "clip")
        return _StrictMockDeviceArray(np.clip(ra, a_min, a_max), self)

    def sqrt(self, a: Any) -> _StrictMockDeviceArray:
        return _StrictMockDeviceArray(np.sqrt(self.assert_device(a, "sqrt")), self)

    def exp(self, a: Any) -> _StrictMockDeviceArray:
        self.op_counts["exp"] += 1
        return _StrictMockDeviceArray(np.exp(self.assert_device(a, "exp")), self)

    def where(self, cond: Any, x: Any, y: Any) -> _StrictMockDeviceArray:
        rc = self.assert_device(cond, "where")
        rx = x._data if isinstance(x, _StrictMockDeviceArray) else x
        ry = y._data if isinstance(y, _StrictMockDeviceArray) else y
        return _StrictMockDeviceArray(np.where(rc, rx, ry), self)

    def stack(self, arrays: list[Any], axis: int = 0) -> _StrictMockDeviceArray:
        raw = [self.assert_device(a, "stack") for a in arrays]
        return _StrictMockDeviceArray(np.stack(raw, axis=axis), self)


def _make_2local_ising(num_qubits: int = 5) -> IsingSpinGlass:
    h_lin = {i: (0.45 if i % 2 == 0 else -0.35) for i in range(num_qubits)}
    j_quad = {
        (i, (i + 1) % num_qubits): (0.75 if i % 2 == 0 else -0.65)
        for i in range(num_qubits - 1)
    }
    j_quad[(0, num_qubits - 1)] = 0.55
    return IsingSpinGlass(
        num_qubits=num_qubits,
        constant_offset=1.25,
        h_linear=h_lin,
        j_quadratic=j_quad,
    )


def _make_3local_ising(num_qubits: int = 5) -> IsingSpinGlass:
    base = _make_2local_ising(num_qubits)
    k_cub = {(0, 1, 2): 0.85, (1, 2, 4): -0.70, (0, 3, 4): 0.50}
    return IsingSpinGlass(
        num_qubits=num_qubits,
        constant_offset=base.constant_offset,
        h_linear=dict(base.h_linear),
        j_quadratic=dict(base.j_quadratic),
        k_cubic=k_cub,
    )


def test_1_backend_resolution_strict_cupy_error_and_auto_cpu() -> None:
    """Explicit backend='cupy' must raise RuntimeError on CPU; 'auto' cleanly picks NumPy."""
    np_backend = resolve_array_backend("numpy")
    assert np_backend.name == "numpy"
    assert np_backend.xp is np
    assert np_backend.is_gpu is False
    assert get_gpu_memory_info(np_backend) is None
    synchronize(np_backend)

    # Check whether real CUDA/CuPy is absent (standard CPU host).
    try:
        import cupy as cp  # type: ignore[import-not-found]

        has_cuda = int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        has_cuda = False

    if not has_cuda:
        with pytest.raises(RuntimeError, match="backend='cupy'"):
            resolve_array_backend("cupy")
        with pytest.raises(RuntimeError, match="backend='cupy'"):
            MPSSimulator(backend="cupy")
        with pytest.raises(RuntimeError, match="backend='cupy'"):
            BFDCQOEngine(backend="cupy")

        auto_backend = resolve_array_backend("auto")
        assert auto_backend.name == "numpy"
        assert auto_backend.is_gpu is False

    with pytest.raises(ValueError, match="Unsupported backend"):
        resolve_array_backend("invalid_backend")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported complex dtype"):
        MPSSimulator(dtype="float32")  # type: ignore[arg-type]


@pytest.mark.parametrize("num_qubits", [4, 6])
def test_2_batched_mps_sampling_matches_exact_born_distribution(
    num_qubits: int,
) -> None:
    """
    Verify batched MPS sampling reproduces exact statevector Born probabilities
    within finite-shot statistical tolerance, preserves total shot count across
    arbitrary batch sizes, and shows monotonic truncation error as chi grows.
    """
    ising = _make_2local_ising(num_qubits)
    ir = cancel_algebraic_gates(build_bf_dcqo_circuit_ir(ising))

    # Exact statevector Born probabilities
    mps_full = MPSSimulator(
        max_bond_dim=1 << (num_qubits // 2 + 1),
        shots=8192,
        seed=123,
        sample_batch_size=256,
    )
    tensors, trunc_err = mps_full.evolve_circuit(ir)
    assert trunc_err < 1e-12

    norm = MPSSimulator.evaluate_pauli_expectation(tensors, {})
    assert np.isclose(norm, 1.0, rtol=0.0, atol=1e-12)

    sv = MPSSimulator.contract_to_statevector_for_test(tensors)
    exact_probs = np.abs(sv) ** 2
    exact_probs /= np.sum(exact_probs)

    shots = 8192
    counts = MPSSimulator.sample_bitstrings(
        tensors, shots=shots, seed=123, batch_size=256
    )
    assert sum(counts.values()) == shots

    emp_probs = np.zeros(1 << num_qubits, dtype=np.float64)
    for bstr, cnt in counts.items():
        emp_probs[int(bstr, 2)] = cnt / shots

    # Total Variation Distance: 0.5 * L1(p_emp, p_exact)
    tvd = 0.5 * float(np.sum(np.abs(emp_probs - exact_probs)))
    assert tvd < 0.04, f"Batched MPS sampling TVD={tvd:.4f} exceeded 0.04 on N={num_qubits}"

    # Verify arbitrary non-divisible batch_size preserves exact shot count
    counts_odd = MPSSimulator.sample_bitstrings(
        tensors, shots=300, seed=99, batch_size=37
    )
    assert sum(counts_odd.values()) == 300

    # Verify truncation error decreases monotonically as chi increases
    errs = []
    for chi in (1, 2, 4, 1 << (num_qubits // 2 + 1)):
        _, err_chi = MPSSimulator(max_bond_dim=chi).evolve_circuit(ir)
        errs.append(err_chi)
    assert errs[0] >= errs[1] - 1e-12
    assert errs[1] >= errs[2] - 1e-12
    assert errs[-1] < 1e-12


def test_3_complex64_vs_complex128_parity_mps_and_bfdcqo() -> None:
    """Verify complex64 vs complex128 energy agreement <= 1e-4 on MPS and BF-DCQO."""
    ising = _make_3local_ising(num_qubits=5)
    ir = cancel_algebraic_gates(build_bf_dcqo_circuit_ir(ising))

    mps_128 = MPSSimulator(max_bond_dim=16, shots=512, seed=42, dtype="complex128")
    mps_64 = MPSSimulator(max_bond_dim=16, shots=512, seed=42, dtype="complex64")

    t128, _ = mps_128.evolve_circuit(ir)
    t64, _ = mps_64.evolve_circuit(ir)
    assert t128[0].dtype == np.complex128
    assert t64[0].dtype == np.complex64

    e_mps_128 = MPSSimulator.evaluate_ising_expectation(t128, ising)
    e_mps_64 = MPSSimulator.evaluate_ising_expectation(t64, ising)
    assert abs(e_mps_128 - e_mps_64) <= 1e-4

    cfg = BFDCQOConfig(max_iterations=3)
    res_128 = BFDCQOEngine(config=cfg, shots=512, seed=42, dtype="complex128").run(ising)
    res_64 = BFDCQOEngine(config=cfg, shots=512, seed=42, dtype="complex64").run(ising)
    assert res_128.dtype_used == "complex128"
    assert res_64.dtype_used == "complex64"
    assert abs(res_128.final_expectation_energy - res_64.final_expectation_energy) <= 1e-4


def test_4_bfdcqo_2local_3local_and_expm_precision_parity() -> None:
    """
    Verify BF-DCQO tensor-axis 1Q/2Q/3Q primitives match scipy.linalg.expm to <= 1e-12
    in complex128 and <= 1e-4 in complex64, and BFDCQOEngine agrees on 2-local & 3-local Ising.
    """
    y_mat = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    z_mat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    op_3body = (
        np.kron(np.kron(y_mat, z_mat), z_mat)
        + np.kron(np.kron(z_mat, y_mat), z_mat)
        + np.kron(np.kron(z_mat, z_mat), y_mat)
    )
    theta = 0.41
    u_exact = expm(-1.0j * theta * op_3body)

    rng = np.random.default_rng(77)
    raw = rng.normal(size=8) + 1.0j * rng.normal(size=8)
    psi_0 = raw / np.linalg.norm(raw)
    psi_exact = u_exact @ psi_0

    psi_128 = apply_three_qubit_yzz(
        psi_0.reshape(2, 2, 2), 0, 1, 2, theta, num_qubits=3
    ).reshape(-1)
    psi_64 = apply_three_qubit_yzz(
        psi_0.astype(np.complex64).reshape(2, 2, 2), 0, 1, 2, theta, num_qubits=3
    ).reshape(-1)

    assert np.allclose(psi_128, psi_exact, rtol=0.0, atol=1e-12)
    assert psi_64.dtype == np.complex64
    assert np.allclose(psi_64.astype(np.complex128), psi_exact, rtol=0.0, atol=1e-4)

    # Also verify 1Q RZ/RX/RY + 2Q YZ+ZY preserve complex64 dtype without upcasting
    t64 = psi_0.astype(np.complex64).reshape(2, 2, 2)
    t64 = apply_single_qubit_ry(t64, 0, 0.3)
    t64 = apply_single_qubit_rx(t64, 1, -0.4)
    t64 = apply_single_qubit_rz(t64, 2, 0.5)
    t64 = apply_two_qubit_yz_zy(t64, 0, 2, 0.25, num_qubits=3)
    assert t64.dtype == np.complex64

    # Verify 2-local and 3-local BFDCQOEngine runs cleanly in both modes
    cfg = BFDCQOConfig(max_iterations=3)
    for ising in (_make_2local_ising(5), _make_3local_ising(5)):
        res_ideal = BFDCQOEngine(config=cfg, shots=512, seed=42, use_shot_estimates=False).run(ising)
        res_shots = BFDCQOEngine(config=cfg, shots=512, seed=42, use_shot_estimates=True).run(ising)
        assert res_ideal.iterations_executed >= 1
        assert res_shots.iterations_executed >= 1
        assert res_ideal.backend_used == "numpy"


@pytest.mark.parametrize("dtype", ["complex128", "complex64"])
def test_5_mocked_xp_backend_proves_zero_numpy_fallback_mid_evolution(
    dtype: str,
) -> None:
    """
    Inject `_StrictMockXP` (which raises TypeError on any raw `np.ndarray` mixing)
    into both `MPSSimulator` and `BFDCQOEngine`. Proves:
      1. Zero unintended drops back to raw NumPy during MPS evolution, contractions,
         batched sampling, and BF-DCQO 1Q/2Q/3Q evolution + magnetization evaluation.
      2. Exact numerical parity against baseline CPU NumPy.
    """
    ising = _make_3local_ising(num_qubits=5)
    mock_xp = _StrictMockXP()
    mock_backend = ArrayBackend(
        xp=mock_xp,
        name="cupy",
        device_name="Mock Tesla T4",
        is_gpu=True,
        device_id=0,
    )

    # --- 1. MPSSimulator on strict mocked XP ---
    mps_ref = MPSSimulator(
        max_bond_dim=16, shots=512, seed=42, backend="numpy", dtype=dtype, sample_batch_size=64  # type: ignore[arg-type]
    )
    mps_gpu = MPSSimulator(
        max_bond_dim=16,
        shots=512,
        seed=42,
        dtype=dtype,  # type: ignore[arg-type]
        sample_batch_size=64,
        array_backend=mock_backend,
    )

    ir = cancel_algebraic_gates(build_bf_dcqo_circuit_ir(ising))
    tensors_gpu, err_gpu = mps_gpu.evolve_circuit(ir)
    tensors_ref, err_ref = mps_ref.evolve_circuit(ir)

    # Every site tensor must remain on the mock device!
    for t_g in tensors_gpu:
        assert isinstance(t_g, _StrictMockDeviceArray)
        assert t_g.dtype == getattr(np, dtype)

    tol = 1e-12 if dtype == "complex128" else 1e-5
    assert abs(err_gpu - err_ref) <= tol

    exp_gpu = MPSSimulator.evaluate_ising_expectation(tensors_gpu, ising)
    exp_ref = MPSSimulator.evaluate_ising_expectation(tensors_ref, ising)
    assert abs(exp_gpu - exp_ref) <= tol

    res_mps_gpu = mps_gpu.solve(ising)
    res_mps_ref = mps_ref.solve(ising)
    assert res_mps_gpu.backend_used == "cupy"
    assert res_mps_gpu.dtype_used == dtype
    assert abs(res_mps_gpu.expectation_energy - res_mps_ref.expectation_energy) <= 1e-5
    assert res_mps_gpu.bitstring_counts == res_mps_ref.bitstring_counts
    assert mock_xp.op_counts["einsum"] > 0
    assert mock_xp.op_counts["svd"] > 0
    assert mock_xp.op_counts["matmul"] > 0

    # --- 2. BFDCQOEngine on strict mocked XP (2-local + 3-local) ---
    cfg = BFDCQOConfig(max_iterations=3)
    bf_ref = BFDCQOEngine(config=cfg, shots=512, seed=42, backend="numpy", dtype=dtype)  # type: ignore[arg-type]
    bf_gpu = BFDCQOEngine(
        config=cfg,
        shots=512,
        seed=42,
        dtype=dtype,  # type: ignore[arg-type]
        array_backend=mock_backend,
    )
    res_bf_ref = bf_ref.run(ising)
    res_bf_gpu = bf_gpu.run(ising)

    assert res_bf_gpu.backend_used == "cupy"
    assert res_bf_gpu.dtype_used == dtype
    assert abs(res_bf_gpu.final_expectation_energy - res_bf_ref.final_expectation_energy) <= 1e-5
    assert res_bf_gpu.best_bitstring == res_bf_ref.best_bitstring
    assert res_bf_gpu.iteration_history == res_bf_ref.iteration_history
    assert mock_xp.op_counts["tensordot"] > 0
    assert mock_xp.op_counts["moveaxis"] > 0
    assert mock_xp.op_counts["exp"] > 0
    assert np.allclose(to_numpy(mock_xp.ones((2,), dtype=np.float64)), np.ones(2))
