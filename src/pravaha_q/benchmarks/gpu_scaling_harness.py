"""
Tyrone GPU / 96-Core Xeon Resume-Safe Benchmark & Ablation Harness
==================================================================
Provides a crash-proof, JSONL-checkpointing execution engine wired to
`configs/paper_ablation_matrix.yaml` with four modular suites:
  - `smoke`: <15s local CPU end-to-end verification across all 3 tracks
  - `gpu-scaling`: high-N / high-chi MPSSimulator + BFDCQOEngine scaling sweep
  - `ablation`: multi-seed, multi-scale coupled optimization ablation (ProcessPool)
  - `noise-qem`: realistic hardware noise (apply_hardware_noise_channel) x CVaR x ZNE
  - `all`: executes gpu-scaling + ablation + noise-qem

Forward-Compatible GPU Dispatch:
  Uses `inspect.signature` before passing `backend=` / `dtype=` to `MPSSimulator`
  and `BFDCQOEngine` so this module runs cleanly standalone on CPU AND automatically
  activates CuPy GPU execution once the GPU engine branch merges into `main`.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import platform
import socket
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import yaml

from pravaha_q.algorithms.bf_dcqo import BFDCQOEngine, sample_bitstring_counts
from pravaha_q.compiler.circuit_ir import build_bf_dcqo_circuit_ir
from pravaha_q.compiler.paulihedral_router import cancel_algebraic_gates
from pravaha_q.config import BFDCQOConfig
from pravaha_q.domain.problem_generator import generate_coupled_problem
from pravaha_q.encodings.pauli_correlation_encoding import MultistagePCEEncoder
from pravaha_q.math_engine.feasibility_repair import FeasibilityRepairEngine
from pravaha_q.math_engine.hubo_builder import VaisheshikaHUBOCompiler
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass, hubo_to_ising
from pravaha_q.math_engine.validator import ScheduleValidator
from pravaha_q.mitigation.cvar_tail_estimator import compute_cvar_expectation
from pravaha_q.mitigation.noise_models import (
    QPUCalibrationProfile,
    apply_hardware_noise_channel,
)
from pravaha_q.mitigation.zne_folding import richardson_zero_noise_extrapolation
from pravaha_q.solvers.classical_baselines import (
    GreedyOperationalSolver,
    SimulatedAnnealingSolver,
    StructuredEnumerationSolver,
)
from pravaha_q.tensor_network.mps_simulator import MPSSimulator
from pravaha_q.version import __version__

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "paper_ablation_matrix.yaml"


@dataclass(frozen=True)
class SuiteRunConfig:
    """Runtime configuration for the Tyrone benchmark harness."""

    mode: str = "smoke"
    backend: str = "auto"
    dtype: str = "complex128"
    device: int = 0
    workers: int = 2
    output_dir: Path = REPO_ROOT / "experiments" / "results" / "tyrone_runs"
    config_path: Path = DEFAULT_CONFIG_PATH
    resume: bool = False
    seeds_override: tuple[int, ...] | None = None
    scales_override: tuple[str, ...] | None = None


def load_ablation_matrix(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load `configs/paper_ablation_matrix.yaml`."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid ablation matrix YAML at {config_path}")
    return data


def _init_worker_threads() -> None:
    """Pin BLAS/OpenMP threads to 1 inside worker processes to prevent oversubscription."""
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_key] = "1"


def _detect_cupy_info(device_id: int = 0) -> tuple[str | None, str]:
    """Return `(cupy_version, gpu_model_name)` without failing on CPU-only machines."""
    try:
        import cupy as cp  # type: ignore[import-not-found]

        cp_ver = str(getattr(cp, "__version__", "unknown"))
        try:
            count = int(cp.cuda.runtime.getDeviceCount())
            if count > 0:
                idx = min(max(int(device_id), 0), count - 1)
                props = cp.cuda.runtime.getDeviceProperties(idx)
                raw_name = props.get("name", b"CUDA GPU")
                gpu_name = (
                    raw_name.decode("utf-8", errors="replace")
                    if isinstance(raw_name, (bytes, bytearray))
                    else str(raw_name)
                )
                return cp_ver, gpu_name
        except RuntimeError:
            return cp_ver, "CuPy-NoCUDA"
        return cp_ver, "CPU-only"
    except ImportError:
        return None, "CPU-only"


def _sample_gpu_vram_mb(device_id: int = 0) -> float | None:
    """Return current CuPy memory pool usage in MiB, or None on CPU-only hosts."""
    try:
        import cupy as cp  # type: ignore[import-not-found]

        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
        with cp.cuda.Device(device_id):
            pool = cp.get_default_memory_pool()
            return round(float(pool.total_bytes()) / (1024.0 * 1024.0), 3)
    except (ImportError, RuntimeError):
        return None


def _run_git_cmd(args: list[str]) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return "unknown"


def collect_provenance(cfg: SuiteRunConfig) -> dict[str, Any]:
    """Collect full hardware, software, and git provenance for reproducibility."""
    cupy_ver, gpu_model = _detect_cupy_info(cfg.device)
    mps_params = inspect.signature(MPSSimulator.__init__).parameters
    bf_params = inspect.signature(BFDCQOEngine.__init__).parameters
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count() or 1,
        "platform": platform.platform(),
        "pravaha_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "cupy_version": cupy_ver,
        "gpu_model": gpu_model,
        "git_commit": _run_git_cmd(["rev-parse", "--short", "HEAD"]),
        "git_branch": _run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"]),
        "mode": cfg.mode,
        "backend_requested": cfg.backend,
        "dtype_requested": cfg.dtype,
        "device_id": cfg.device,
        "workers": cfg.workers,
        "mps_supports_backend_kwarg": "backend" in mps_params,
        "bf_dcqo_supports_backend_kwarg": "backend" in bf_params,
    }


def _synchronize_backend(obj: Any) -> None:
    """Synchronize CUDA stream if `obj` carries an active GPU `array_backend`."""
    arr_backend = getattr(obj, "array_backend", None)
    if arr_backend is None or not getattr(arr_backend, "is_gpu", False):
        return
    try:
        from pravaha_q.tensor_network.gpu_backend import synchronize

        synchronize(arr_backend)
    except ImportError:
        cuda = getattr(getattr(arr_backend, "xp", None), "cuda", None)
        stream = getattr(cuda, "Stream", None) if cuda is not None else None
        if stream is not None and hasattr(stream, "null"):
            stream.null.synchronize()


def build_mps_simulator(
    max_bond_dim: int,
    shots: int,
    seed: int,
    backend: str = "auto",
    dtype: str = "complex128",
    device_id: int | None = None,
) -> tuple[MPSSimulator, str]:
    """
    Instantiate `MPSSimulator` with forward-compatible `inspect.signature` checks
    for Agent 1's optional `backend=`, `dtype=`, and `device_id=` kwargs.
    """
    sig_params = inspect.signature(MPSSimulator.__init__).parameters
    kwargs: dict[str, Any] = {
        "max_bond_dim": max_bond_dim,
        "shots": shots,
        "seed": seed,
    }
    if "backend" in sig_params:
        kwargs["backend"] = backend
    if "dtype" in sig_params:
        kwargs["dtype"] = dtype
    if "device_id" in sig_params and device_id is not None:
        kwargs["device_id"] = device_id

    sim = MPSSimulator(**kwargs)
    active_backend = str(
        getattr(sim, "backend_used", getattr(sim, "backend_name", "numpy"))
    )
    return sim, active_backend


def build_bf_dcqo_engine(
    config: BFDCQOConfig,
    shots: int,
    seed: int,
    use_shot_estimates: bool = True,
    backend: str = "auto",
    dtype: str = "complex128",
    device_id: int | None = None,
) -> tuple[BFDCQOEngine, str]:
    """
    Instantiate `BFDCQOEngine` with forward-compatible `inspect.signature` checks
    for Agent 1's optional `backend=`, `dtype=`, and `device_id=` kwargs.
    """
    sig_params = inspect.signature(BFDCQOEngine.__init__).parameters
    kwargs: dict[str, Any] = {
        "config": config,
        "shots": shots,
        "seed": seed,
        "use_shot_estimates": use_shot_estimates,
    }
    if "backend" in sig_params:
        kwargs["backend"] = backend
    if "dtype" in sig_params:
        kwargs["dtype"] = dtype
    if "device_id" in sig_params and device_id is not None:
        kwargs["device_id"] = device_id

    engine = BFDCQOEngine(**kwargs)
    active_backend = str(
        getattr(engine, "backend_used", getattr(engine, "backend_name", "numpy"))
    )
    return engine, active_backend


def _build_synthetic_ising(num_qubits: int, seed: int) -> IsingSpinGlass:
    """Build a deterministic coupled 2-local Ising instance for N-qubit scaling sweeps."""
    rng = np.random.default_rng(seed + 1009 * num_qubits)
    h_linear = {i: round(float(rng.uniform(-1.0, 1.0)), 4) for i in range(num_qubits)}
    j_quad: dict[tuple[int, int], float] = {}
    for i in range(num_qubits - 1):
        j_quad[(i, i + 1)] = round(float(rng.uniform(-1.2, 1.2)), 4)
    for i in range(0, num_qubits - 2, 2):
        j_quad[(i, i + 2)] = round(float(rng.uniform(-0.6, 0.6)), 4)
    return IsingSpinGlass(
        num_qubits=num_qubits,
        constant_offset=0.0,
        h_linear=h_linear,
        j_quadratic=j_quad,
    )


def _build_dense_entangled_ising(num_qubits: int, seed: int) -> IsingSpinGlass:
    """
    Build a 2D-grid + long-range entangled Ising instance whose circuits genuinely
    saturate MPS bond dimensions chi = 16, 32, 64, 128 across bipartitions.
    """
    rng = np.random.default_rng(seed + 4099 * num_qubits)
    h_linear = {i: round(float(rng.uniform(-1.0, 1.0)), 4) for i in range(num_qubits)}
    j_quad: dict[tuple[int, int], float] = {}

    def _add_edge(u: int, v: int, lo: float, hi: float) -> None:
        a, b = (u, v) if u < v else (v, u)
        if a != b and (a, b) not in j_quad:
            j_quad[(a, b)] = round(float(rng.uniform(lo, hi)), 4)

    cols = max(2, math.isqrt(num_qubits))
    for i in range(num_qubits):
        r, c = divmod(i, cols)
        if c + 1 < cols and i + 1 < num_qubits:
            _add_edge(i, i + 1, -1.2, 1.2)
        if i + cols < num_qubits:
            _add_edge(i, i + cols, -1.2, 1.2)
        if c + 1 < cols and i + cols + 1 < num_qubits:
            _add_edge(i, i + cols + 1, -0.9, 0.9)

    half = max(num_qubits // 2, 1)
    third = max(num_qubits // 3, 2)
    for i in range(half):
        _add_edge(i, (i + half) % num_qubits, -1.0, 1.0)
        _add_edge(i, (i + third) % num_qubits, -0.8, 0.8)

    return IsingSpinGlass(
        num_qubits=num_qubits,
        constant_offset=0.0,
        h_linear=h_linear,
        j_quadratic=j_quad,
    )


def load_completed_run_keys(runs_jsonl: Path) -> set[str]:
    """Load already-completed deterministic `run_key` values from `runs.jsonl`."""
    keys: set[str] = set()
    if not runs_jsonl.exists():
        return keys
    with runs_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            key = obj.get("run_key")
            if isinstance(key, str) and key:
                keys.add(key)
    return keys


def append_run_record(runs_jsonl: Path, record: dict[str, Any]) -> None:
    """Immediately append and flush a single completed run record to `runs.jsonl`."""
    runs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with runs_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()


def load_all_records(runs_jsonl: Path) -> list[dict[str, Any]]:
    """Read all valid records from `runs.jsonl`, deduplicated by `run_key`."""
    by_key: dict[str, dict[str, Any]] = {}
    if not runs_jsonl.exists():
        return []
    with runs_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            key = obj.get("run_key")
            if isinstance(key, str) and key:
                by_key[key] = obj
    return list(by_key.values())


def _execute_mps_scaling_task(task: dict[str, Any]) -> dict[str, Any]:
    n = int(task["num_qubits"])
    chi = int(task["max_bond_dim"])
    shots = int(task["shots"])
    seed = int(task["seed"])
    backend = str(task["backend"])
    dtype = str(task["dtype"])
    device = int(task["device"])

    topology = str(task.get("topology", "chain_1d"))
    ising = (
        _build_dense_entangled_ising(n, seed)
        if topology == "dense"
        else _build_synthetic_ising(n, seed)
    )
    ir = cancel_algebraic_gates(build_bf_dcqo_circuit_ir(ising))
    sim, active_backend = build_mps_simulator(
        max_bond_dim=chi,
        shots=shots,
        seed=seed,
        backend=backend,
        dtype=dtype,
        device_id=device if backend in ("cupy", "auto") else None,
    )

    _synchronize_backend(sim)
    t0 = time.perf_counter()
    tensors, trunc_err = sim.evolve_circuit(ir)
    exp_energy = MPSSimulator.evaluate_ising_expectation(tensors, ising)
    sample_params = inspect.signature(sim.sample_bitstrings).parameters
    sample_kwargs: dict[str, Any] = {"shots": shots, "seed": seed}
    if "batch_size" in sample_params:
        sample_kwargs["batch_size"] = int(getattr(sim, "sample_batch_size", 256))
    counts = sim.sample_bitstrings(tensors, **sample_kwargs)
    _synchronize_backend(sim)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    achieved_bond = max(
        max(int(t.shape[0]), int(t.shape[2])) for t in tensors
    )
    best_bstr = min(counts.keys(), key=ising.evaluate_bitstring) if counts else "0" * n
    best_e = float(ising.evaluate_bitstring(best_bstr))

    return {
        "run_key": task["run_key"],
        "section": "gpu_scaling",
        "engine": "mps_dense" if topology == "dense" else "mps_simulator",
        "topology": topology,
        "num_qubits": n,
        "max_bond_dim": chi,
        "achieved_max_bond": achieved_bond,
        "shots": shots,
        "seed": seed,
        "backend_requested": backend,
        "backend_active": active_backend,
        "dtype": dtype,
        "elapsed_ms": round(elapsed_ms, 3),
        "truncation_error": round(float(trunc_err), 8),
        "expectation_energy": round(float(exp_energy), 6),
        "best_energy": round(best_e, 6),
        "peak_vram_mb": _sample_gpu_vram_mb(device),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def _execute_bf_dcqo_scaling_task(task: dict[str, Any]) -> dict[str, Any]:
    n = int(task["num_qubits"])
    shots = int(task["shots"])
    iters = int(task["max_iterations"])
    seed = int(task["seed"])
    backend = str(task["backend"])
    dtype = str(task["dtype"])
    device = int(task["device"])

    ising = _build_synthetic_ising(n, seed)
    engine, active_backend = build_bf_dcqo_engine(
        config=BFDCQOConfig(max_iterations=iters),
        shots=shots,
        seed=seed,
        use_shot_estimates=True,
        backend=backend,
        dtype=dtype,
        device_id=device if backend in ("cupy", "auto") else None,
    )

    _synchronize_backend(engine)
    t0 = time.perf_counter()
    res = engine.run(ising)
    _synchronize_backend(engine)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "run_key": task["run_key"],
        "section": "gpu_scaling",
        "engine": "bf_dcqo_engine",
        "num_qubits": n,
        "max_bond_dim": None,
        "achieved_max_bond": None,
        "shots": shots,
        "seed": seed,
        "backend_requested": backend,
        "backend_active": active_backend,
        "dtype": dtype,
        "elapsed_ms": round(elapsed_ms, 3),
        "iterations_executed": res.iterations_executed,
        "expectation_energy": round(float(res.final_expectation_energy), 6),
        "best_energy": round(float(res.best_energy), 6),
        "peak_vram_mb": _sample_gpu_vram_mb(device),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def _execute_ablation_task(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one (scale, seed, solver) ablation point; safe for ProcessPoolExecutor."""
    scale = task["scale"]
    seed = int(task["seed"])
    solver_id = str(task["solver_id"])
    backend = str(task["backend"])
    dtype = str(task["dtype"])

    prob = generate_coupled_problem(
        num_nodes=int(scale["nodes"]),
        num_tasks=int(scale["tasks"]),
        num_power_states=int(scale["power_states"]),
        seed=seed,
        name=str(scale["label"]),
    )
    hubo = VaisheshikaHUBOCompiler(enable_cubic_terms=False).compile(prob)
    ising = hubo_to_ising(hubo)
    validator = ScheduleValidator(prob)
    repair_engine = FeasibilityRepairEngine(prob, hubo)

    pce_qubits = scale.get("pce_qubits")
    num_qubits_used = prob.total_binary_variables
    apply_repair = True
    t0 = time.perf_counter()

    if solver_id == "exact_spectral":
        enum_res = StructuredEnumerationSolver().solve_problem(prob, hubo)
        raw_bstr = enum_res.best_bitstring
        apply_repair = False
    elif solver_id == "random_repair":
        rng = np.random.default_rng(seed)
        raw_bstr = "".join(
            str(int(b))
            for b in rng.integers(0, 2, size=prob.total_binary_variables)
        )
    elif solver_id == "greedy_repair":
        raw_bstr = GreedyOperationalSolver().solve_problem(prob, hubo).best_bitstring
    elif solver_id == "simulated_annealing":
        raw_bstr = SimulatedAnnealingSolver(steps=250, seed=seed).solve(ising).best_bitstring
    elif solver_id == "bf_dcqo_iter4":
        bf_engine, _ = build_bf_dcqo_engine(
            config=BFDCQOConfig(max_iterations=4),
            shots=512,
            seed=seed,
            use_shot_estimates=True,
            backend=backend,
            dtype=dtype,
        )
        raw_bstr = bf_engine.run(ising).best_bitstring
    elif solver_id == "mps_tensor_network":
        mps_sim, _ = build_mps_simulator(
            max_bond_dim=16,
            shots=256,
            seed=seed,
            backend=backend,
            dtype=dtype,
        )
        raw_bstr = mps_sim.solve(ising).best_bitstring
    elif solver_id == "multistage_pce":
        k_q = int(pce_qubits) if pce_qubits is not None else min(4, prob.total_binary_variables)
        pce_res = MultistagePCEEncoder(
            num_qubits=k_q, ansatz_layers=2, seed=seed
        ).solve(ising)
        raw_bstr = pce_res.best_bitstring
        num_qubits_used = pce_res.num_qubits_used
    else:
        raise ValueError(f"Unsupported ablation solver_id: {solver_id}")

    solver_ms = (time.perf_counter() - t0) * 1000.0
    raw_val = validator.validate(raw_bstr)
    raw_energy = float(hubo.evaluate(raw_bstr))

    if apply_repair:
        rep = repair_engine.repair_and_decode(raw_bstr)
        total_ms = solver_ms + rep.repair_time_ms
        rep_valid = rep.is_feasible
        rep_cost = rep.repaired_operational_cost_f
        rep_energy = rep.repaired_energy
        hamming = rep.hamming_distance
        status = rep.solver_status.value
    else:
        total_ms = solver_ms
        rep_valid = raw_val.is_valid
        rep_cost = raw_val.operational_cost_f
        rep_energy = raw_energy
        hamming = 0
        status = "OPTIMAL" if rep_valid else "UNKNOWN"

    return {
        "run_key": task["run_key"],
        "section": "ablation",
        "scale_label": str(scale["label"]),
        "num_binary_variables": prob.total_binary_variables,
        "num_qubits_used": int(num_qubits_used),
        "seed": seed,
        "solver_id": solver_id,
        "raw_is_valid": bool(raw_val.is_valid),
        "raw_operational_cost_f": raw_val.operational_cost_f,
        "repaired_is_valid": bool(rep_valid),
        "repaired_operational_cost_f": rep_cost,
        "repaired_surrogate_energy_e": round(float(rep_energy), 6),
        "hamming_repair_distance": int(hamming),
        "solver_status": status,
        "elapsed_ms": round(float(total_ms), 3),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def _execute_noise_qem_task(task: dict[str, Any]) -> dict[str, Any]:
    error_rate = float(task["error_rate"])
    cvar_alpha = float(task["cvar_alpha"])
    zne_folds = tuple(float(c) for c in task["zne_folds"])
    shots = int(task["shots"])
    seed = int(task["seed"])

    prob = generate_coupled_problem(
        num_nodes=2,
        num_tasks=3,
        num_power_states=1,
        seed=seed,
        name="NoiseQEM-6Q",
    )
    hubo = VaisheshikaHUBOCompiler(enable_cubic_terms=False).compile(prob)
    ising = hubo_to_ising(hubo)
    ir = cancel_algebraic_gates(build_bf_dcqo_circuit_ir(ising))

    t0 = time.perf_counter()
    ideal_sv = ir.simulate_statevector()
    ideal_probs = np.abs(ideal_sv) ** 2
    ideal_probs = ideal_probs / np.sum(ideal_probs)
    ideal_exp = float(np.sum(ideal_probs * ising.diagonal_vector()))

    profile = QPUCalibrationProfile(
        gate_1q_error=round(0.1 * error_rate, 8),
        gate_2q_error=error_rate,
        readout_error=min(round(2.0 * error_rate, 8), 0.25),
    )

    raw_fold_exps: list[float] = []
    cvar_fold_exps: list[float] = []
    fold1_counts: dict[str, int] = {}

    for idx, fold in enumerate(zne_folds):
        noisy_probs = apply_hardware_noise_channel(
            ideal_probs=ideal_probs,
            num_qubits=ising.num_qubits,
            num_1q_gates=ir.count_1q_gates(),
            num_2q_gates=ir.count_2q_gates(),
            profile=profile,
            zne_scale_factor=fold,
        )
        counts = sample_bitstring_counts(
            noisy_probs, num_qubits=ising.num_qubits, shots=shots, seed=seed + idx * 31
        )
        if idx == 0:
            fold1_counts = counts
        raw_exp = compute_cvar_expectation(counts, ising.evaluate_bitstring, alpha=1.0)
        cvar_exp = compute_cvar_expectation(
            counts, ising.evaluate_bitstring, alpha=cvar_alpha
        )
        raw_fold_exps.append(round(raw_exp, 6))
        cvar_fold_exps.append(round(cvar_exp, 6))

    zne_raw = richardson_zero_noise_extrapolation(
        scale_factors=zne_folds,
        measured_expectations=tuple(raw_fold_exps),
    )
    zne_cvar = richardson_zero_noise_extrapolation(
        scale_factors=zne_folds,
        measured_expectations=tuple(cvar_fold_exps),
    )

    best_noisy_bstr = (
        min(fold1_counts.keys(), key=ising.evaluate_bitstring)
        if fold1_counts
        else "0" * ising.num_qubits
    )
    repaired = FeasibilityRepairEngine(prob, hubo).repair_and_decode(best_noisy_bstr)

    raw_err = abs(raw_fold_exps[0] - ideal_exp)
    zne_err = abs(zne_raw - ideal_exp)
    err_reduction_pct = (
        round(100.0 * (raw_err - zne_err) / max(raw_err, 1e-9), 2)
        if raw_err > 1e-9
        else 0.0
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "run_key": task["run_key"],
        "section": "noise_qem",
        "num_qubits": ising.num_qubits,
        "seed": seed,
        "error_rate_2q": error_rate,
        "cvar_alpha": cvar_alpha,
        "zne_folds": list(zne_folds),
        "shots": shots,
        "ideal_expectation": round(ideal_exp, 6),
        "raw_fold1_expectation": raw_fold_exps[0],
        "cvar_fold1_expectation": cvar_fold_exps[0],
        "zne_extrapolated_raw": round(zne_raw, 6),
        "zne_extrapolated_cvar": round(zne_cvar, 6),
        "raw_abs_error": round(raw_err, 6),
        "zne_abs_error": round(zne_err, 6),
        "zne_error_reduction_pct": err_reduction_pct,
        "repaired_operational_cost_f": repaired.repaired_operational_cost_f,
        "repaired_is_feasible": repaired.is_feasible,
        "elapsed_ms": round(elapsed_ms, 3),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def _build_task_plan(
    cfg: SuiteRunConfig, matrix: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Construct deterministic task queues for the requested suite mode."""
    yaml_seeds = [int(s) for s in matrix.get("seeds", [42, 108, 256, 512, 1024])]
    seeds = list(cfg.seeds_override) if cfg.seeds_override else yaml_seeds

    yaml_scales = list(matrix.get("problem_scales", []))
    if cfg.scales_override:
        allowed = set(cfg.scales_override)
        scales = [s for s in yaml_scales if s.get("label") in allowed]
    else:
        scales = yaml_scales

    noise_cfg = matrix.get("noise_sweep_depolarizing_2q", {})
    error_rates = [float(x) for x in noise_cfg.get("error_rates", [0.0, 0.005, 0.01])]
    cvar_alphas = [float(x) for x in noise_cfg.get("cvar_alphas", [1.0, 0.25])]
    zne_folds = [int(x) for x in noise_cfg.get("zne_folds", [1, 3, 5])]

    plan: dict[str, list[dict[str, Any]]] = {
        "gpu_scaling": [],
        "ablation": [],
        "noise_qem": [],
    }

    if cfg.mode == "smoke":
        smoke_seed = seeds[0]
        for n in (6, 8):
            for chi in (4, 8):
                plan["gpu_scaling"].append(
                    {
                        "run_key": (
                            f"gpu_scaling::mps::N={n}::chi={chi}"
                            f"::backend={cfg.backend}::dtype={cfg.dtype}::seed={smoke_seed}"
                        ),
                        "kind": "mps",
                        "num_qubits": n,
                        "max_bond_dim": chi,
                        "shots": 128,
                        "seed": smoke_seed,
                        "backend": cfg.backend,
                        "dtype": cfg.dtype,
                        "device": cfg.device,
                    }
                )
        for n in (6, 8):
            plan["gpu_scaling"].append(
                {
                    "run_key": (
                        f"gpu_scaling::bf_dcqo::N={n}"
                        f"::backend={cfg.backend}::dtype={cfg.dtype}::seed={smoke_seed}"
                    ),
                    "kind": "bf_dcqo",
                    "num_qubits": n,
                    "shots": 128,
                    "max_iterations": 2,
                    "seed": smoke_seed,
                    "backend": cfg.backend,
                    "dtype": cfg.dtype,
                    "device": cfg.device,
                }
            )
        smoke_scale = (
            scales[0]
            if scales
            else {
                "label": "Small-Direct-8Q",
                "nodes": 2,
                "tasks": 3,
                "power_states": 1,
                "total_vars": 8,
            }
        )
        for solver_id in (
            "exact_spectral",
            "greedy_repair",
            "bf_dcqo_iter4",
            "mps_tensor_network",
        ):
            plan["ablation"].append(
                {
                    "run_key": (
                        f"ablation::{smoke_scale['label']}::{solver_id}::seed={smoke_seed}"
                    ),
                    "scale": smoke_scale,
                    "seed": smoke_seed,
                    "solver_id": solver_id,
                    "backend": cfg.backend,
                    "dtype": cfg.dtype,
                }
            )
        for err in (0.0, 0.01):
            for alpha in (1.0, 0.25):
                plan["noise_qem"].append(
                    {
                        "run_key": (
                            f"noise_qem::err={err:.4f}::alpha={alpha:.2f}::seed={smoke_seed}"
                        ),
                        "error_rate": err,
                        "cvar_alpha": alpha,
                        "zne_folds": zne_folds,
                        "shots": 256,
                        "seed": smoke_seed,
                    }
                )
        return plan

    if cfg.mode in ("gpu-scaling", "all"):
        scale_seed = seeds[0]
        for n in (8, 12, 16, 20, 24):
            for chi in (8, 16, 32, 64, 128):
                plan["gpu_scaling"].append(
                    {
                        "run_key": (
                            f"gpu_scaling::mps::N={n}::chi={chi}"
                            f"::backend={cfg.backend}::dtype={cfg.dtype}::seed={scale_seed}"
                        ),
                        "kind": "mps",
                        "num_qubits": n,
                        "max_bond_dim": chi,
                        "shots": 512,
                        "seed": scale_seed,
                        "backend": cfg.backend,
                        "dtype": cfg.dtype,
                        "device": cfg.device,
                    }
                )
        bf_ns = [8, 12, 16, 18, 20, 22]
        if cfg.dtype == "complex64" and cfg.backend == "cupy":
            bf_ns.append(24)
        for n in bf_ns:
            plan["gpu_scaling"].append(
                {
                    "run_key": (
                        f"gpu_scaling::bf_dcqo::N={n}"
                        f"::backend={cfg.backend}::dtype={cfg.dtype}::seed={scale_seed}"
                    ),
                    "kind": "bf_dcqo",
                    "num_qubits": n,
                    "shots": 1024,
                    "max_iterations": 3,
                    "seed": scale_seed,
                    "backend": cfg.backend,
                    "dtype": cfg.dtype,
                    "device": cfg.device,
                }
            )

    if cfg.mode == "dense-mps":
        scale_seed = seeds[0]
        for n in (10, 12, 14, 16):
            for chi in (16, 32, 64, 128):
                plan["gpu_scaling"].append(
                    {
                        "run_key": (
                            f"dense_mps::mps::N={n}::chi={chi}"
                            f"::backend={cfg.backend}::dtype={cfg.dtype}::seed={scale_seed}"
                        ),
                        "kind": "mps",
                        "topology": "dense",
                        "num_qubits": n,
                        "max_bond_dim": chi,
                        "shots": 512,
                        "seed": scale_seed,
                        "backend": cfg.backend,
                        "dtype": cfg.dtype,
                        "device": cfg.device,
                    }
                )
        return plan

    if cfg.mode in ("ablation", "all"):
        for scale in scales:
            is_compressed = scale.get("pce_qubits") is not None or int(
                scale.get("total_vars", 0)
            ) > 12
            solvers: tuple[str, ...]
            if is_compressed:
                solvers = (
                    "random_repair",
                    "greedy_repair",
                    "simulated_annealing",
                    "multistage_pce",
                )
            else:
                solvers = (
                    "exact_spectral",
                    "random_repair",
                    "greedy_repair",
                    "simulated_annealing",
                    "bf_dcqo_iter4",
                    "mps_tensor_network",
                )
            for seed in seeds:
                for solver_id in solvers:
                    plan["ablation"].append(
                        {
                            "run_key": (
                                f"ablation::{scale['label']}::{solver_id}::seed={seed}"
                            ),
                            "scale": scale,
                            "seed": seed,
                            "solver_id": solver_id,
                            "backend": cfg.backend,
                            "dtype": cfg.dtype,
                        }
                    )

    if cfg.mode in ("noise-qem", "all"):
        qem_seed = seeds[0]
        for err in error_rates:
            for alpha in cvar_alphas:
                plan["noise_qem"].append(
                    {
                        "run_key": (
                            f"noise_qem::err={err:.4f}::alpha={alpha:.2f}::seed={qem_seed}"
                        ),
                        "error_rate": err,
                        "cvar_alpha": alpha,
                        "zne_folds": zne_folds,
                        "shots": 2048,
                        "seed": qem_seed,
                    }
                )

    return plan


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build structured section summaries from all checkpointed JSONL records."""
    gpu_rows = [r for r in records if r.get("section") == "gpu_scaling"]
    ablation_rows = [r for r in records if r.get("section") == "ablation"]
    qem_rows = [r for r in records if r.get("section") == "noise_qem"]

    # Group ablation by (scale_label, solver_id)
    abl_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in ablation_rows:
        key = (str(r["scale_label"]), str(r["solver_id"]))
        abl_groups.setdefault(key, []).append(r)

    ablation_summary: list[dict[str, Any]] = []
    for (scale_label, solver_id), grp in sorted(abl_groups.items()):
        costs = [
            float(x["repaired_operational_cost_f"])
            for x in grp
            if x.get("repaired_is_valid") and x.get("repaired_operational_cost_f") is not None
        ]
        latencies = [float(x["elapsed_ms"]) for x in grp]
        hammings = [int(x["hamming_repair_distance"]) for x in grp]
        ablation_summary.append(
            {
                "scale_label": scale_label,
                "solver_id": solver_id,
                "runs": len(grp),
                "raw_feasibility_pct": round(
                    100.0 * sum(1 for x in grp if x.get("raw_is_valid")) / max(len(grp), 1),
                    2,
                ),
                "repaired_feasibility_pct": round(
                    100.0
                    * sum(1 for x in grp if x.get("repaired_is_valid"))
                    / max(len(grp), 1),
                    2,
                ),
                "mean_cost_f": round(float(np.mean(costs)), 4) if costs else None,
                "std_cost_f": round(float(np.std(costs)), 4) if costs else None,
                "mean_hamming": round(float(np.mean(hammings)), 2),
                "mean_latency_ms": round(float(np.mean(latencies)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            }
        )

    gpu_rows_sorted = sorted(
        gpu_rows,
        key=lambda r: (
            str(r.get("engine", "")),
            int(r.get("num_qubits", 0)),
            int(r.get("max_bond_dim") or 0),
        ),
    )
    qem_rows_sorted = sorted(
        qem_rows,
        key=lambda r: (
            float(r.get("error_rate_2q", 0.0)),
            float(r.get("cvar_alpha", 1.0)),
        ),
    )

    return {
        "gpu_scaling": gpu_rows_sorted,
        "ablation": ablation_summary,
        "noise_qem": qem_rows_sorted,
    }


def _escape_latex(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


def render_tyrone_latex_tables(
    aggregated: dict[str, Any], provenance: dict[str, Any]
) -> str:
    """Emit publication-ready LaTeX tables for GPU scaling, ablation, and QEM."""
    lines: list[str] = [
        f"% Auto-generated by PravahaQ Tyrone Harness (v{provenance['pravaha_version']}, "
        f"git={provenance['git_commit']}, gpu={provenance['gpu_model']})",
        "",
    ]

    gpu_rows = aggregated.get("gpu_scaling", [])
    if gpu_rows:
        lines.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{PravahaQ Tensor-Network MPS \\& BF-DCQO Scaling Telemetry.}",
                "\\label{tab:tyrone_gpu_scaling}",
                "\\begin{tabular}{llccccc}",
                "\\toprule",
                "\\textbf{Engine} & \\textbf{Backend} & $N$ & $\\chi$ & \\textbf{Time (ms)} & \\textbf{Trunc. Err} & \\textbf{VRAM (MiB)} \\\\",
                "\\midrule",
            ]
        )
        for r in gpu_rows:
            chi_str = str(r["max_bond_dim"]) if r.get("max_bond_dim") is not None else "--"
            trunc_str = (
                f"{r['truncation_error']:.2e}"
                if r.get("truncation_error") is not None
                else "--"
            )
            vram_str = (
                f"{r['peak_vram_mb']:.1f}"
                if r.get("peak_vram_mb") is not None
                else "--"
            )
            lines.append(
                f"{_escape_latex(str(r['engine']))} & "
                f"{_escape_latex(str(r['backend_active']))} & "
                f"{r['num_qubits']} & {chi_str} & "
                f"{r['elapsed_ms']:.2f} & {trunc_str} & {vram_str} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    abl_rows = aggregated.get("ablation", [])
    if abl_rows:
        lines.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{Multi-Scale Coupled Infrastructure Ablation Results.}",
                "\\label{tab:tyrone_ablation}",
                "\\begin{tabular}{llccccc}",
                "\\toprule",
                "\\textbf{Scale} & \\textbf{Solver} & \\textbf{Runs} & \\textbf{Rep. Valid} & \\textbf{Mean $F(x)$} & \\textbf{Avg Hamming} & \\textbf{p95 (ms)} \\\\",
                "\\midrule",
            ]
        )
        for r in abl_rows:
            cost_str = f"{r['mean_cost_f']:.3f}" if r.get("mean_cost_f") is not None else "N/A"
            lines.append(
                f"{_escape_latex(str(r['scale_label']))} & "
                f"{_escape_latex(str(r['solver_id']))} & "
                f"{r['runs']} & {r['repaired_feasibility_pct']:.1f}\\% & "
                f"{cost_str} & {r['mean_hamming']:.2f} & {r['p95_latency_ms']:.2f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    qem_rows = aggregated.get("noise_qem", [])
    if qem_rows:
        lines.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{Hardware-Calibrated Noise, CVaR, and ZNE Mitigation Sweep.}",
                "\\label{tab:tyrone_noise_qem}",
                "\\begin{tabular}{cccccc}",
                "\\toprule",
                "$p_{2Q}$ & $\\alpha_{\\text{CVaR}}$ & \\textbf{Ideal $\\langle H\\rangle$} & \\textbf{Raw (c=1)} & \\textbf{ZNE (c=0)} & \\textbf{CVaR+ZNE} \\\\",
                "\\midrule",
            ]
        )
        for r in qem_rows:
            lines.append(
                f"{r['error_rate_2q']:.3f} & {r['cvar_alpha']:.2f} & "
                f"{r['ideal_expectation']:.3f} & {r['raw_fold1_expectation']:.3f} & "
                f"{r['zne_extrapolated_raw']:.3f} & {r['zne_extrapolated_cvar']:.3f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    return "\n".join(lines)


def run_tyrone_suite(cfg: SuiteRunConfig) -> dict[str, Any]:
    """
    Execute the requested Tyrone benchmark suite with immediate JSONL checkpointing,
    deterministic `--resume` skipping, and final `summary.json` + `tyrone_tables.tex`
    emission.
    """
    t_suite_start = time.perf_counter()
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_jsonl = output_dir / "runs.jsonl"
    summary_json = output_dir / "summary.json"
    tables_tex = output_dir / "tyrone_tables.tex"

    if not cfg.resume and runs_jsonl.exists():
        runs_jsonl.unlink()

    completed_keys = load_completed_run_keys(runs_jsonl) if cfg.resume else set()
    matrix = load_ablation_matrix(cfg.config_path)
    plan = _build_task_plan(cfg, matrix)

    newly_executed = 0
    skipped_resumed = 0

    # 1. GPU/MPS Scaling (sequential to preserve accurate VRAM & timing measurements)
    for task in plan["gpu_scaling"]:
        if task["run_key"] in completed_keys:
            skipped_resumed += 1
            continue
        rec = (
            _execute_mps_scaling_task(task)
            if task["kind"] == "mps"
            else _execute_bf_dcqo_scaling_task(task)
        )
        append_run_record(runs_jsonl, rec)
        completed_keys.add(task["run_key"])
        newly_executed += 1

    # 2. Multi-scale Ablation (bounded ProcessPoolExecutor when workers > 1)
    pending_ablation: list[dict[str, Any]] = []
    for task in plan["ablation"]:
        if task["run_key"] in completed_keys:
            skipped_resumed += 1
        else:
            pending_ablation.append(task)

    if pending_ablation:
        use_pool = cfg.workers > 1 and len(pending_ablation) > 1 and cfg.mode != "smoke"
        if use_pool:
            with ProcessPoolExecutor(
                max_workers=cfg.workers, initializer=_init_worker_threads
            ) as executor:
                future_map = {
                    executor.submit(_execute_ablation_task, task): task
                    for task in pending_ablation
                }
                for fut in as_completed(future_map):
                    rec = fut.result()
                    append_run_record(runs_jsonl, rec)
                    completed_keys.add(rec["run_key"])
                    newly_executed += 1
        else:
            for task in pending_ablation:
                rec = _execute_ablation_task(task)
                append_run_record(runs_jsonl, rec)
                completed_keys.add(rec["run_key"])
                newly_executed += 1

    # 3. Noise / CVaR / ZNE Sweep
    for task in plan["noise_qem"]:
        if task["run_key"] in completed_keys:
            skipped_resumed += 1
            continue
        rec = _execute_noise_qem_task(task)
        append_run_record(runs_jsonl, rec)
        completed_keys.add(task["run_key"])
        newly_executed += 1

    all_records = load_all_records(runs_jsonl)
    provenance = collect_provenance(cfg)
    aggregated = _aggregate_records(all_records)
    total_wall_s = round(time.perf_counter() - t_suite_start, 3)

    summary_payload: dict[str, Any] = {
        "provenance": provenance,
        "execution_stats": {
            "total_checkpointed_runs": len(all_records),
            "newly_executed_runs": newly_executed,
            "skipped_resumed_runs": skipped_resumed,
            "suite_wall_clock_s": total_wall_s,
        },
        "summary": aggregated,
    }

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    tex_content = render_tyrone_latex_tables(aggregated, provenance)
    with tables_tex.open("w", encoding="utf-8") as f:
        f.write(tex_content)

    return summary_payload
