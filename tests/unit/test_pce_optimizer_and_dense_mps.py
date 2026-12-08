"""Unit tests for Batch 2: PCE adjoint optimizer, on-device BF-DCQO diagonal,
empirical MPS auto-crossover, and dense entangled MPS GPU scaling harness."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pravaha_q.algorithms.bf_dcqo import BFDCQOConfig, BFDCQOEngine, _compute_ising_diagonal_xp
from pravaha_q.benchmarks.gpu_scaling_harness import (
    SuiteRunConfig,
    _build_dense_entangled_ising,
    _build_task_plan,
    _execute_ablation_task,
    run_tyrone_suite,
)
from pravaha_q.encodings.pauli_correlation_encoding import (
    MultistagePCEEncoder,
    compute_stage_loss_and_grad,
    generate_pauli_correlator_basis,
)
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass
from pravaha_q.tensor_network import mps_simulator as mps_mod
from pravaha_q.tensor_network.gpu_backend import ArrayBackend
from pravaha_q.tensor_network.mps_simulator import (
    AUTO_GPU_BOND_DIM_THRESHOLD,
    MPSSimulator,
)


class _StrictMockXP:
    """Minimal NumPy-backed mock xp namespace verifying on-device array ops."""

    complex64 = np.complex64
    complex128 = np.complex128
    float32 = np.float32
    float64 = np.float64
    int32 = np.int32
    int64 = np.int64
    pi = np.pi

    def __init__(self) -> None:
        self.calls: list[str] = []

    def full(self, shape: Any, fill_value: Any, dtype: Any = None) -> np.ndarray:
        self.calls.append("full")
        return np.full(shape, fill_value, dtype=dtype)

    def asarray(self, obj: Any, dtype: Any = None) -> np.ndarray:
        self.calls.append("asarray")
        return np.asarray(obj, dtype=dtype)

    def zeros(self, shape: Any, dtype: Any = None) -> np.ndarray:
        self.calls.append("zeros")
        return np.zeros(shape, dtype=dtype)

    def exp(self, x: Any) -> np.ndarray:
        self.calls.append("exp")
        return np.exp(x)

    def abs(self, x: Any) -> np.ndarray:
        self.calls.append("abs")
        return np.abs(x)

    def sum(self, x: Any, axis: Any = None) -> Any:
        self.calls.append("sum")
        return np.sum(x, axis=axis)

    def argmax(self, x: Any) -> Any:
        self.calls.append("argmax")
        return np.argmax(x)


def _make_mixed_3local_ising(num_vars: int, seed: int = 17) -> IsingSpinGlass:
    rng = np.random.default_rng(seed)
    h_linear = {i: float(rng.uniform(-1.2, 1.2)) for i in range(num_vars)}
    j_quadratic: dict[tuple[int, int], float] = {}
    for i in range(num_vars):
        for j in range(i + 1, min(i + 4, num_vars)):
            j_quadratic[(i, j)] = float(rng.uniform(-0.8, 0.8))
    k_cubic: dict[tuple[int, int, int], float] = {}
    for i in range(0, num_vars - 2, 2):
        k_cubic[(i, i + 1, i + 2)] = float(rng.uniform(-0.5, 0.5))
    return IsingSpinGlass(
        num_qubits=num_vars,
        constant_offset=3.25,
        h_linear=h_linear,
        j_quadratic=j_quadratic,
        k_cubic=k_cubic,
    )


def test_pce_analytical_gradient_matches_central_finite_diff() -> None:
    """Reverse-mode adjoint gradient must match central finite differences to <= 1e-6."""
    n_qubits = 4
    num_vars = 12
    layers = 2
    ising = _make_mixed_3local_ising(num_vars=num_vars, seed=19)
    correlators = generate_pauli_correlator_basis(
        num_qubits=n_qubits, num_variables=num_vars, max_body_k=2
    )
    masks = [MultistagePCEEncoder._compile_pauli_mask(c, n_qubits) for c in correlators]
    scale = max(ising.spectral_scale, 1.0)

    rng = np.random.default_rng(42)
    params = rng.uniform(-0.8, 0.8, size=2 * n_qubits * layers)
    alpha, beta = 3.5, 0.2

    loss_val, analytic_grad = compute_stage_loss_and_grad(
        params=params,
        num_qubits=n_qubits,
        layers=layers,
        masks=masks,
        ising=ising,
        alpha=alpha,
        beta=beta,
        scale=scale,
    )
    assert np.isfinite(loss_val)
    assert analytic_grad.shape == params.shape

    eps = 1e-6
    fd_grad = np.zeros_like(params)
    for k in range(len(params)):
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[k] += eps
        p_minus[k] -= eps
        l_plus, _ = compute_stage_loss_and_grad(
            p_plus, n_qubits, layers, masks, ising, alpha, beta, scale
        )
        l_minus, _ = compute_stage_loss_and_grad(
            p_minus, n_qubits, layers, masks, ising, alpha, beta, scale
        )
        fd_grad[k] = (l_plus - l_minus) / (2.0 * eps)

    max_err = float(np.max(np.abs(analytic_grad - fd_grad)))
    assert max_err <= 1e-6, f"Analytical PCE gradient mismatch: max_err={max_err:.3e}"


@pytest.mark.parametrize(
    "scale,old_baseline",
    [
        (
            {
                "label": "Large-Compressed-48V-6Q",
                "nodes": 4,
                "tasks": 10,
                "power_states": 2,
                "pce_qubits": 6,
            },
            76.62,
        ),
        (
            {
                "label": "Industrial-Compressed-84V-7Q",
                "nodes": 6,
                "tasks": 12,
                "power_states": 2,
                "pce_qubits": 7,
            },
            116.88,
        ),
    ],
)
def test_pce_zero_warnings_and_beats_random_and_old_baseline(
    scale: dict[str, Any], old_baseline: float
) -> None:
    """PCE (L-BFGS-B) must emit 0 warnings and beat random_repair + old COBYLA baseline."""
    pce_costs: list[float] = []
    rand_costs: list[float] = []

    for seed in (42, 108):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pce_row = _execute_ablation_task(
                {
                    "run_key": f"test:{scale['label']}:{seed}:multistage_pce",
                    "scale": scale,
                    "seed": seed,
                    "solver_id": "multistage_pce",
                    "backend": "numpy",
                    "dtype": "complex64",
                    "device_id": 0,
                }
            )
        assert len(caught) == 0, f"Unexpected warnings in multistage_pce: {[str(w.message) for w in caught]}"
        assert pce_row["repaired_is_valid"] is True
        pce_costs.append(float(pce_row["repaired_operational_cost_f"]))

        rand_row = _execute_ablation_task(
            {
                "run_key": f"test:{scale['label']}:{seed}:random_repair",
                "scale": scale,
                "seed": seed,
                "solver_id": "random_repair",
                "backend": "numpy",
                "dtype": "complex64",
                "device_id": 0,
            }
        )
        rand_costs.append(float(rand_row["repaired_operational_cost_f"]))

    mean_pce = float(np.mean(pce_costs))
    mean_rand = float(np.mean(rand_costs))
    assert mean_pce < mean_rand, (
        f"{scale['label']}: multistage_pce ({mean_pce:.3f}) did not beat random_repair ({mean_rand:.3f})"
    )
    assert mean_pce < old_baseline, (
        f"{scale['label']}: multistage_pce ({mean_pce:.3f}) did not improve over old baseline ({old_baseline:.2f})"
    )


def test_pce_cobyla_emits_zero_maxfun_warnings() -> None:
    """Explicit optimizer='cobyla' must auto-scale maxiter and emit 0 warnings."""
    ising = _make_mixed_3local_ising(num_vars=48, seed=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = MultistagePCEEncoder(
            num_qubits=6, ansatz_layers=2, optimizer="cobyla", num_restarts=1, seed=42
        ).solve(ising)
    assert len(caught) == 0, f"COBYLA emitted warnings: {[str(w.message) for w in caught]}"
    assert len(res.best_bitstring) == 48


def test_bf_dcqo_on_device_diagonal_parity_and_no_host_fallback() -> None:
    """_compute_ising_diagonal_xp must match diagonal_vector() in float64 & float32 including 3-local."""
    ising = _make_mixed_3local_ising(num_vars=8, seed=108)
    ref_diag = ising.diagonal_vector()

    diag_f64 = _compute_ising_diagonal_xp(ising, np, np.float64)
    assert diag_f64.dtype == np.float64
    assert float(np.max(np.abs(diag_f64 - ref_diag))) <= 1e-12

    diag_f32 = _compute_ising_diagonal_xp(ising, np, np.float32)
    assert diag_f32.dtype == np.float32
    assert float(np.max(np.abs(diag_f32.astype(np.float64) - ref_diag))) <= 1e-5

    # Verify strict mock xp path never drops back to host diagonal_vector()
    mock_xp = _StrictMockXP()
    diag_mock = _compute_ising_diagonal_xp(ising, mock_xp, mock_xp.float32)
    assert diag_mock.dtype == np.float32
    assert "full" in mock_xp.calls
    assert float(np.max(np.abs(diag_mock.astype(np.float64) - ref_diag))) <= 1e-5

    # Also verify full BFDCQOEngine.run parity between complex128 and complex64
    res64 = BFDCQOEngine(config=BFDCQOConfig(max_iterations=2), backend="numpy", dtype="complex128").run(ising)
    res32 = BFDCQOEngine(config=BFDCQOConfig(max_iterations=2), backend="numpy", dtype="complex64").run(ising)
    assert abs(res64.best_energy - res32.best_energy) <= 1e-4


def test_mps_auto_backend_empirical_crossover_and_strict_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    """backend='auto' selects numpy for chi < 64 and cupy for chi >= 64; explicit cupy is strict."""
    calls: list[str] = []

    def fake_resolve(backend: str = "numpy", device_id: int | None = None) -> ArrayBackend:
        calls.append(backend)
        if backend == "numpy":
            return ArrayBackend(name="numpy", xp=np, is_gpu=False, device_id=None, device_name="CPU")
        if backend == "auto":
            return ArrayBackend(name="cupy", xp=np, is_gpu=True, device_id=0, device_name="Mock T4")
        raise RuntimeError("CuPy/CUDA unavailable in CPU test environment")

    monkeypatch.setattr(mps_mod, "resolve_array_backend", fake_resolve)

    assert AUTO_GPU_BOND_DIM_THRESHOLD == 64

    sim_small = MPSSimulator(max_bond_dim=32, backend="auto", dtype="complex64")
    assert sim_small.backend_name == "numpy"
    assert calls[-1] == "numpy"

    sim_large = MPSSimulator(max_bond_dim=64, backend="auto", dtype="complex64")
    assert sim_large.backend_name == "cupy"
    assert calls[-1] == "auto"

    with pytest.raises(RuntimeError, match="CuPy/CUDA unavailable"):
        MPSSimulator(max_bond_dim=16, backend="cupy", dtype="complex64")
    assert calls[-1] == "cupy"


def test_dense_entangled_ising_saturates_mps_and_harness_plans(tmp_path: Path) -> None:
    """Dense entangled Ising saturates chi>=16; dense-mps & gpu-scaling plans + smoke <15s."""
    ising = _build_dense_entangled_ising(num_qubits=10, seed=42)
    assert len(ising.j_quadratic) >= 18  # 2D grid + long-range couplings

    sim = MPSSimulator(max_bond_dim=32, shots=128, seed=42, backend="numpy", dtype="complex64")
    res = sim.solve(ising)
    assert res.achieved_max_bond >= 16

    # Check --mode dense-mps task plan
    cfg_dense = SuiteRunConfig(mode="dense-mps", backend="numpy", dtype="complex64", output_dir=tmp_path)
    plan_dense = _build_task_plan(cfg_dense, {"seeds": [42], "problem_scales": []})
    mps_tasks = [t for t in plan_dense["gpu_scaling"] if t.get("kind") == "mps"]
    assert len(mps_tasks) == 16  # 4 N values x 4 chi values
    assert {t["num_qubits"] for t in mps_tasks} == {10, 12, 14, 16}
    assert {t["max_bond_dim"] for t in mps_tasks} == {16, 32, 64, 128}
    assert all(t["topology"] == "dense" for t in mps_tasks)

    # Check --mode gpu-scaling BF-DCQO N grid (including N=24 only for cupy + complex64)
    cfg_gpu_c64 = SuiteRunConfig(mode="gpu-scaling", backend="cupy", dtype="complex64", output_dir=tmp_path)
    plan_gpu_c64 = _build_task_plan(cfg_gpu_c64, {"seeds": [42], "problem_scales": []})
    bf_n_c64 = sorted({t["num_qubits"] for t in plan_gpu_c64["gpu_scaling"] if t.get("kind") == "bf_dcqo"})
    assert bf_n_c64 == [8, 12, 16, 18, 20, 22, 24]

    cfg_cpu_c128 = SuiteRunConfig(mode="gpu-scaling", backend="numpy", dtype="complex128", output_dir=tmp_path)
    plan_cpu_c128 = _build_task_plan(cfg_cpu_c128, {"seeds": [42], "problem_scales": []})
    bf_n_c128 = sorted({t["num_qubits"] for t in plan_cpu_c128["gpu_scaling"] if t.get("kind") == "bf_dcqo"})
    assert bf_n_c128 == [8, 12, 16, 18, 20, 22]

    # Check --mode smoke completes well within <15s
    t0 = time.perf_counter()
    smoke_out = run_tyrone_suite(
        SuiteRunConfig(mode="smoke", backend="numpy", dtype="complex64", output_dir=tmp_path / "smoke")
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Smoke mode took {elapsed:.2f}s (>= 15s budget)"
    assert "provenance" in smoke_out
