"""
Unit tests for Task 2 (Batch 1):
  1. Hardware-calibrated O(N * 2^N) noise channel (`apply_hardware_noise_channel`)
     — simplex preservation, zero-noise identity, monotonic ZNE entropy scaling,
     and N=12 scalability without dense 2^N x 2^N matrices.
  2. Resume-safe Tyrone benchmark CLI (`experiments/run_tyrone_gpu_suite.py`)
     — `--mode smoke` < 15s execution, valid JSONL/JSON/LaTeX emission, and
     `--resume` idempotency with zero duplicate rows.
  3. Opt-in live `IBMRuntimeHardwareSession` (`QiskitRuntimeService` + `SamplerV2`)
     — mocked end-to-end transpile/submit/extract path, `inspect_backend()` (0 shots),
     `max_shots_cap` guard, dual-flag safety in `run_ibm_qpu_smoke.py`, and zero
     API token leakage in metadata or logs.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass
from pravaha_q.mitigation.noise_models import (
    QPUCalibrationProfile,
    apply_hardware_noise_channel,
)
from pravaha_q.solvers.base import ExecutionMode
from pravaha_q.solvers.ibm_runtime_hardware import IBMRuntimeHardwareSession

REPO_ROOT = Path(__file__).resolve().parents[2]


def _shannon_entropy(probs: np.ndarray) -> float:
    p = probs[probs > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def _load_script_module(script_rel_path: str, module_name: str) -> Any:
    script_path = REPO_ROOT / script_rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hardware_noise_simplex_zero_noise_and_monotonic_zne() -> None:
    """Verify simplex validity, zero-noise identity, and monotonic ZNE entropy growth."""
    n = 6
    dim = 1 << n
    ideal = np.zeros(dim, dtype=np.float64)
    ideal[5] = 0.85
    ideal[19] = 0.10
    ideal[42] = 0.05

    # 1. Zero-noise profile reduces identically to ideal_probs
    zero_profile = QPUCalibrationProfile(
        t1_us=float("inf"),
        t2_us=float("inf"),
        gate_1q_error=0.0,
        gate_2q_error=0.0,
        readout_error=0.0,
    )
    out_zero = apply_hardware_noise_channel(
        ideal_probs=ideal,
        num_qubits=n,
        num_1q_gates=24,
        num_2q_gates=18,
        profile=zero_profile,
        zne_scale_factor=1.0,
    )
    assert np.allclose(out_zero, ideal, atol=1e-12)
    assert abs(float(np.sum(out_zero)) - 1.0) < 1e-12

    # 2. Realistic Heron-like profile: entropy increases monotonically for ZNE folds 1 -> 3 -> 5
    hw_profile = QPUCalibrationProfile(
        t1_us=215.0,
        t2_us=168.0,
        gate_1q_error=0.0005,
        gate_2q_error=0.008,
        readout_error=0.012,
    )
    entropies: list[float] = []
    for scale in (1.0, 3.0, 5.0):
        noisy = apply_hardware_noise_channel(
            ideal_probs=ideal,
            num_qubits=n,
            num_1q_gates=30,
            num_2q_gates=20,
            profile=hw_profile,
            zne_scale_factor=scale,
        )
        assert np.all(noisy >= 0.0)
        assert abs(float(np.sum(noisy)) - 1.0) < 1e-12
        entropies.append(_shannon_entropy(noisy))

    assert _shannon_entropy(ideal) < entropies[0] < entropies[1] < entropies[2]


def test_hardware_noise_scales_cleanly_at_12_qubits() -> None:
    """Verify O(N * 2^N) tensor-axis contraction stays fast and normalized at N=12."""
    n = 12
    dim = 1 << n
    ideal = np.zeros(dim, dtype=np.float64)
    ideal[0] = 0.7
    ideal[dim - 1] = 0.3

    profile = QPUCalibrationProfile(
        t1_us=200.0,
        t2_us=150.0,
        gate_1q_error=0.0003,
        gate_2q_error=0.005,
        readout_error=0.01,
    )
    t0 = time.perf_counter()
    noisy = apply_hardware_noise_channel(
        ideal_probs=ideal,
        num_qubits=n,
        num_1q_gates=60,
        num_2q_gates=40,
        profile=profile,
        zne_scale_factor=3.0,
    )
    elapsed_s = time.perf_counter() - t0

    assert noisy.shape == (dim,)
    assert np.all(noisy >= 0.0)
    assert abs(float(np.sum(noisy)) - 1.0) < 1e-12
    assert elapsed_s < 2.0


def test_tyrone_suite_smoke_and_resume_idempotency(tmp_path: Path) -> None:
    """Verify --mode smoke runs in <15s and --resume skips all completed run_keys."""
    cli_mod = _load_script_module(
        "experiments/run_tyrone_gpu_suite.py", "run_tyrone_gpu_suite_test"
    )
    out_dir = tmp_path / "tyrone_smoke"

    t0 = time.perf_counter()
    rc1 = cli_mod.main(
        [
            "--mode",
            "smoke",
            "--backend",
            "numpy",
            "--dtype",
            "complex128",
            "--workers",
            "1",
            "--output-dir",
            str(out_dir),
        ]
    )
    elapsed_s = time.perf_counter() - t0

    assert rc1 == 0
    assert elapsed_s < 15.0

    runs_jsonl = out_dir / "runs.jsonl"
    summary_json = out_dir / "summary.json"
    tables_tex = out_dir / "tyrone_tables.tex"
    assert runs_jsonl.exists()
    assert summary_json.exists()
    assert tables_tex.exists()

    lines_first = [ln for ln in runs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary_first = json.loads(summary_json.read_text(encoding="utf-8"))
    assert len(lines_first) == summary_first["execution_stats"]["total_checkpointed_runs"]
    assert summary_first["execution_stats"]["newly_executed_runs"] == len(lines_first)
    assert summary_first["execution_stats"]["skipped_resumed_runs"] == 0
    assert "git_commit" in summary_first["provenance"]
    assert "numpy_version" in summary_first["provenance"]

    tex_text = tables_tex.read_text(encoding="utf-8")
    assert "\\begin{table*}" in tex_text
    assert "\\toprule" in tex_text
    assert "\\bottomrule" in tex_text

    # Re-run with --resume: must skip every run_key and append zero duplicate rows
    rc2 = cli_mod.main(
        [
            "--mode",
            "smoke",
            "--backend",
            "numpy",
            "--dtype",
            "complex128",
            "--workers",
            "1",
            "--output-dir",
            str(out_dir),
            "--resume",
        ]
    )
    assert rc2 == 0

    lines_second = [ln for ln in runs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary_second = json.loads(summary_json.read_text(encoding="utf-8"))
    assert len(lines_second) == len(lines_first)
    assert summary_second["execution_stats"]["newly_executed_runs"] == 0
    assert summary_second["execution_stats"]["skipped_resumed_runs"] == len(lines_first)


def _install_mock_qiskit_runtime(
    monkeypatch: pytest.MonkeyPatch,
    recorded_calls: dict[str, Any],
    counts_to_return: dict[str, int],
) -> None:
    """Install lightweight mock qiskit + qiskit_ibm_runtime modules for offline tests."""

    class _MockInst:
        def __init__(self, qubits: tuple[int, ...]) -> None:
            self.qubits = qubits

    class _MockQuantumCircuit:
        def __init__(self, num_qubits: int, num_clbits: int = 0) -> None:
            self.num_qubits = num_qubits
            self.num_clbits = num_clbits
            self.data: list[_MockInst] = []
            self.measured = False

        def h(self, q: int) -> None:
            self.data.append(_MockInst((q,)))

        def x(self, q: int) -> None:
            self.data.append(_MockInst((q,)))

        def rx(self, _theta: float, q: int) -> None:
            self.data.append(_MockInst((q,)))

        def ry(self, _theta: float, q: int) -> None:
            self.data.append(_MockInst((q,)))

        def rz(self, _theta: float, q: int) -> None:
            self.data.append(_MockInst((q,)))

        def cx(self, u: int, v: int) -> None:
            self.data.append(_MockInst((u, v)))

        def swap(self, u: int, v: int) -> None:
            self.data.append(_MockInst((u, v)))

        def measure(self, qargs: Any, cargs: Any) -> None:
            self.measured = True
            recorded_calls["measured_via_register"] = (list(qargs), list(cargs))

        def measure_all(self, add_bits: bool = True) -> None:
            self.measured = True
            recorded_calls["measure_all_add_bits"] = add_bits

        def depth(self) -> int:
            return max(len(self.data), 1)

    class _MockPassManager:
        def run(self, qc: _MockQuantumCircuit) -> _MockQuantumCircuit:
            recorded_calls["transpiled"] = True
            return qc

    def _mock_generate_preset_pass_manager(
        optimization_level: int = 3, backend: Any = None
    ) -> _MockPassManager:
        recorded_calls["optimization_level"] = optimization_level
        recorded_calls["pm_backend"] = getattr(backend, "name", None)
        return _MockPassManager()

    class _MockGateParam:
        def __init__(self, name: str, value: float) -> None:
            self.name = name
            self.value = value

    class _MockGateProp:
        def __init__(self, qubits: tuple[int, ...], err: float) -> None:
            self.qubits = qubits
            self.parameters = [_MockGateParam("gate_error", err)]

    class _MockBackend:
        name = "ibm_fez"
        num_qubits = 156

        def status(self) -> Any:
            return types.SimpleNamespace(
                operational=True, pending_jobs=3, status_msg="active"
            )

        def properties(self) -> Any:
            return types.SimpleNamespace(
                gates=[
                    _MockGateProp((0, 1), 0.0021),
                    _MockGateProp((1, 2), 0.0034),
                    _MockGateProp((2, 3), 0.0029),
                ]
            )

    class _MockService:
        def __init__(self, **kwargs: Any) -> None:
            recorded_calls["service_channel"] = kwargs.get("channel")
            recorded_calls["service_instance"] = kwargs.get("instance")
            recorded_calls["token_passed"] = bool(kwargs.get("token"))

        def backend(self, name: str) -> _MockBackend:
            recorded_calls["requested_backend"] = name
            return _MockBackend()

        def least_busy(
            self,
            operational: bool = True,
            simulator: bool = False,
            min_num_qubits: int = 1,
        ) -> _MockBackend:
            recorded_calls["least_busy_args"] = (
                operational,
                simulator,
                min_num_qubits,
            )
            return _MockBackend()

    class _MockJoinedData:
        def get_counts(self) -> dict[str, int]:
            return dict(counts_to_return)

    class _MockPubResult:
        def join_data(self) -> _MockJoinedData:
            return _MockJoinedData()

    class _MockJob:
        def job_id(self) -> str:
            return "mock-job-12345"

        def result(self) -> list[_MockPubResult]:
            return [_MockPubResult()]

    class _MockSamplerV2:
        def __init__(self, mode: Any = None) -> None:
            recorded_calls["sampler_mode"] = getattr(mode, "name", None)

        def run(self, pubs: list[Any], shots: int = 1024) -> _MockJob:
            recorded_calls["sampler_shots"] = shots
            recorded_calls["sampler_pub_count"] = len(pubs)
            return _MockJob()

    qiskit_mod = types.ModuleType("qiskit")
    qiskit_mod.QuantumCircuit = _MockQuantumCircuit  # type: ignore[attr-defined]
    transpiler_mod = types.ModuleType("qiskit.transpiler")
    preset_mod = types.ModuleType("qiskit.transpiler.preset_passmanagers")
    preset_mod.generate_preset_pass_manager = _mock_generate_preset_pass_manager  # type: ignore[attr-defined]
    runtime_mod = types.ModuleType("qiskit_ibm_runtime")
    runtime_mod.QiskitRuntimeService = _MockService  # type: ignore[attr-defined]
    runtime_mod.SamplerV2 = _MockSamplerV2  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "qiskit", qiskit_mod)
    monkeypatch.setitem(sys.modules, "qiskit.transpiler", transpiler_mod)
    monkeypatch.setitem(
        sys.modules, "qiskit.transpiler.preset_passmanagers", preset_mod
    )
    monkeypatch.setitem(sys.modules, "qiskit_ibm_runtime", runtime_mod)


def test_ibm_runtime_live_mock_guard_and_zero_token_leakage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify mocked SamplerV2 live path, inspect_backend, max_shots_cap, and no secret leak."""
    secret_token = "SUPER_SECRET_IBM_TOKEN_DO_NOT_LEAK_999"
    recorded: dict[str, Any] = {}
    # Non-palindromic little-endian Qiskit keys -> reversed to PravahaQ big-endian
    mock_counts = {"1000": 600, "0001": 424}
    expected_big_endian_counts = {"0001": 600, "1000": 424}
    _install_mock_qiskit_runtime(monkeypatch, recorded, mock_counts)

    ising = IsingSpinGlass(
        num_qubits=4,
        h_linear={0: -0.9, 1: 0.7, 2: -0.5, 3: 0.4},
        j_quadratic={(0, 1): 0.8, (1, 2): -0.6, (2, 3): 0.5},
    )

    # 1. inspect_backend() consumes 0 shots and leaks no token
    session = IBMRuntimeHardwareSession(
        backend_name="ibm_fez",
        shots=1024,
        api_token=secret_token,
        live_hardware=True,
        channel="ibm_quantum_platform",
        instance="ibm-q/open/main",
        max_shots_cap=2048,
    )
    info = session.inspect_backend()
    assert info["backend_name"] == "ibm_fez"
    assert info["num_qubits"] == 156
    assert info["pending_jobs"] == 3
    assert info["shots_consumed"] == 0
    assert info["median_2q_error"] == pytest.approx(0.0029)
    assert secret_token not in json.dumps(info)

    # 2. Live execution path via mocked QiskitRuntimeService + SamplerV2
    res = session.solve(ising)
    assert res.execution_mode == ExecutionMode.HARDWARE
    assert res.metadata["is_fallback"] is False
    assert res.metadata["job_id"] == "mock-job-12345"
    assert res.metadata["hardware_status"] == "LIVE_HARDWARE_COMPLETED"
    assert int(res.metadata["transpiled_depth"]) >= 1
    assert int(res.metadata["transpiled_2q_gates"]) >= 0
    assert recorded["optimization_level"] == 3
    assert recorded["sampler_shots"] == 1024
    assert recorded["measured_via_register"] == ([0, 1, 2, 3], [0, 1, 2, 3])
    assert "measure_all_add_bits" not in recorded
    assert res.bitstring_counts == expected_big_endian_counts

    # Token must NEVER appear in metadata, repr, or stdout/stderr
    assert secret_token not in json.dumps(res.metadata)
    assert secret_token not in repr(res)
    captured = capsys.readouterr()
    assert secret_token not in captured.out
    assert secret_token not in captured.err

    # 3. max_shots_cap guard raises ValueError before submitting
    capped_session = IBMRuntimeHardwareSession(
        backend_name="ibm_fez",
        shots=8192,
        api_token=secret_token,
        live_hardware=True,
        max_shots_cap=4096,
    )
    with pytest.raises(ValueError, match="max_shots_cap"):
        capped_session.solve(ising)

    # 4. CLI safety: --submit without --confirm-live-qpu is blocked; --dry-run spends 0 shots
    smoke_cli = _load_script_module(
        "experiments/run_ibm_qpu_smoke.py", "run_ibm_qpu_smoke_test"
    )
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", secret_token)

    rc_blocked = smoke_cli.main(["--backend", "ibm_fez", "--submit"])
    assert rc_blocked == 2

    rc_dry = smoke_cli.main(["--backend", "ibm_fez", "--dry-run"])
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    assert secret_token not in dry_out
    dry_payload = json.loads(dry_out)
    assert dry_payload["mode"] == "DRY_RUN"
    assert dry_payload["shots_spent"] == 0
    assert dry_payload["backend_inspection"]["backend_name"] == "ibm_fez"

    # 5. least_busy auto-selection resolves operational real QPU via service.least_busy
    lb_session = IBMRuntimeHardwareSession(
        backend_name="least_busy",
        shots=512,
        api_token=secret_token,
        live_hardware=True,
    )
    lb_info = lb_session.inspect_backend(min_num_qubits=6)
    assert lb_info["backend_name"] == "ibm_fez"
    assert recorded["least_busy_args"] == (True, False, 6)


def test_mps_scaling_task_honors_requested_shots_and_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_execute_mps_scaling_task` forwards `shots` and `seed` to `sample_bitstrings`."""
    from pravaha_q.benchmarks.gpu_scaling_harness import _execute_mps_scaling_task
    from pravaha_q.tensor_network.mps_simulator import MPSSimulator

    observed: dict[str, Any] = {}
    orig_sample = MPSSimulator.sample_bitstrings

    def _spy_sample(
        tensors: Any,
        shots: int = 256,
        seed: int = 42,
        batch_size: int = 256,
    ) -> dict[str, int]:
        observed["shots"] = shots
        observed["seed"] = seed
        observed["batch_size"] = batch_size
        return orig_sample(tensors, shots=shots, seed=seed, batch_size=batch_size)

    monkeypatch.setattr(MPSSimulator, "sample_bitstrings", staticmethod(_spy_sample))

    rec = _execute_mps_scaling_task(
        {
            "run_key": "test::mps::shots",
            "num_qubits": 4,
            "max_bond_dim": 4,
            "shots": 64,
            "seed": 123,
            "backend": "numpy",
            "dtype": "complex128",
            "device": 0,
        }
    )
    assert rec["shots"] == 64
    assert observed["shots"] == 64
    assert observed["seed"] == 123
