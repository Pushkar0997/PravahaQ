"""
Unit Tests for IQM Resonance Hardware Adapter, Smoke CLI & Batch 3 Paper Fig 10
===============================================================================
Verifies:
  1. `IQMRuntimeHardwareSession` credential handling (`IQM_TOKEN` / `IQM_API_Key`),
     honest unavailability vs explicit fallback, and safe offline default (`live_hardware=False`).
  2. Mocked `iqm.qiskit_iqm.IQMProvider` 0-credit `inspect_backend()` and shot-guarded
     `live_hardware=True` execution (single-register `measure`, big-endian count reversal,
     `ExecutionMode.HARDWARE`, `is_fallback=False`, `job_id`, and zero token leakage).
  3. `experiments/run_iqm_qpu_smoke.py` dual-flag `--submit --confirm-live-qpu` guard
     and safe `--dry-run` default.
  4. `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=tmp_path)` builds
     non-empty vector PDF and PNG without dirtying tracked `paper/figures/`.
  5. Exact numerical cross-check of `paper/main.tex` Batch 2 & IBM `ibm_marrakesh`
     citations against committed JSON artifacts.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest

from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass
from pravaha_q.math_engine.validator import SolverStatus
from pravaha_q.solvers.base import ExecutionMode
from pravaha_q.solvers.iqm_runtime_hardware import IQMRuntimeHardwareSession

ROOT_DIR = Path(__file__).resolve().parents[2]
PAPER_BUILDER_PATH = ROOT_DIR / "paper" / "build_paper_and_figures.py"
MAIN_TEX_PATH = ROOT_DIR / "paper" / "main.tex"
IQM_SMOKE_CLI_PATH = ROOT_DIR / "experiments" / "run_iqm_qpu_smoke.py"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_4q_ising() -> IsingSpinGlass:
    return IsingSpinGlass(
        num_qubits=4,
        constant_offset=0.5,
        h_linear={0: -1.0, 1: 0.7, 2: -0.4, 3: 0.9},
        j_quadratic={(0, 1): -0.8, (1, 2): 0.6, (2, 3): -0.5},
        k_cubic={},
    )


def _install_fake_iqm_provider(
    monkeypatch: pytest.MonkeyPatch,
    *,
    raw_counts: dict[str, int] | None = None,
    job_id: str = "iqm-job-garnet-001",
    fail_on_connect: str | None = None,
) -> dict[str, Any]:
    """Install a lightweight fake `iqm.qiskit_iqm.IQMProvider` in `sys.modules`."""
    call_log: dict[str, Any] = {"provider_calls": [], "run_calls": []}

    class _FakeCouplingMap:
        def get_edges(self) -> list[tuple[int, int]]:
            return [(i, i + 1) for i in range(19)]

    class _FakeResult:
        def get_counts(self) -> dict[str, int]:
            return dict(raw_counts or {"0011": 320, "1010": 192})

    class _FakeJob:
        def job_id(self) -> str:
            return job_id

        def result(self) -> _FakeResult:
            return _FakeResult()

    class _FakeIQMBackend:
        name = "iqm_garnet"
        num_qubits = 20
        operation_names = ["cz", "r", "measure"]
        coupling_map = _FakeCouplingMap()

        def run(self, circuit: Any, shots: int = 1024) -> _FakeJob:
            call_log["run_calls"].append({"circuit": circuit, "shots": shots})
            return _FakeJob()

    class _FakeIQMProvider:
        def __init__(
            self,
            url: str,
            *,
            quantum_computer: str | None = None,
            token: str | None = None,
        ) -> None:
            call_log["provider_calls"].append(
                {
                    "url": url,
                    "quantum_computer": quantum_computer,
                    "token": token,
                }
            )
            if fail_on_connect is not None:
                raise RuntimeError(fail_on_connect)

        def get_backend(self) -> _FakeIQMBackend:
            return _FakeIQMBackend()

    iqm_pkg = types.ModuleType("iqm")
    qiskit_iqm_mod = types.ModuleType("iqm.qiskit_iqm")
    qiskit_iqm_mod.IQMProvider = _FakeIQMProvider  # type: ignore[attr-defined]
    iqm_pkg.qiskit_iqm = qiskit_iqm_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "iqm", iqm_pkg)
    monkeypatch.setitem(sys.modules, "iqm.qiskit_iqm", qiskit_iqm_mod)
    return call_log


def test_iqm_adapter_no_credentials_honest_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IQM_TOKEN", raising=False)
    monkeypatch.delenv("IQM_API_Key", raising=False)
    ising = _sample_4q_ising()

    strict_sess = IQMRuntimeHardwareSession(allow_simulator_fallback=False)
    assert not strict_sess.is_hardware_configured()
    res = strict_sess.solve(ising)
    assert res.execution_mode == ExecutionMode.HARDWARE
    assert res.solver_status == SolverStatus.UNKNOWN
    assert res.metadata["hardware_status"] == "UNAVAILABLE_NO_CREDENTIALS"
    assert res.metadata["is_fallback"] is False

    fb_sess = IQMRuntimeHardwareSession(shots=128, allow_simulator_fallback=True)
    fb_res = fb_sess.solve(ising)
    assert fb_res.execution_mode == ExecutionMode.SHOT_SIMULATION
    assert fb_res.metadata["is_fallback"] is True


def test_iqm_adapter_env_vars_and_offline_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "iqm_super_secret_token_998877"
    monkeypatch.delenv("IQM_TOKEN", raising=False)
    monkeypatch.setenv("IQM_API_Key", secret)

    sess = IQMRuntimeHardwareSession(shots=128)
    assert sess.is_hardware_configured()
    assert sess.server_url == "https://resonance.meetiqm.com/"
    assert sess.quantum_computer == "garnet"
    assert sess.live_hardware is False
    assert sess.max_shots_cap == 2048

    res = sess.solve(_sample_4q_ising())
    assert res.execution_mode == ExecutionMode.SHOT_SIMULATION
    assert res.metadata["hardware_status"] == "CREDENTIALS_DETECTED_OFFLINE_SIM"
    assert res.metadata["is_fallback"] is True
    assert secret not in json.dumps(res.metadata)


def test_iqm_inspect_backend_zero_credits_and_no_token_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "iqm_secret_inspect_12345"
    call_log = _install_fake_iqm_provider(monkeypatch)

    sess = IQMRuntimeHardwareSession(api_token=secret)
    info = sess.inspect_backend(min_num_qubits=6)

    assert info["backend_name"] == "iqm_garnet"
    assert info["num_qubits"] == 20
    assert info["meets_min_qubits"] is True
    assert info["shots_consumed"] == 0
    assert info["credits_consumed"] == 0
    assert len(call_log["provider_calls"]) == 1
    assert call_log["provider_calls"][0]["url"] == "https://resonance.meetiqm.com/"
    assert call_log["provider_calls"][0]["quantum_computer"] == "garnet"
    assert len(call_log["run_calls"]) == 0
    assert secret not in json.dumps(info)


def test_iqm_connect_error_redacts_token(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "iqm_secret_must_never_leak_xyz"
    _install_fake_iqm_provider(
        monkeypatch, fail_on_connect=f"Auth failed for token={secret}"
    )
    sess = IQMRuntimeHardwareSession(api_token=secret)
    with pytest.raises(RuntimeError) as exc_info:
        sess.inspect_backend()
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_iqm_live_hardware_single_register_endian_reversal_and_shot_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "iqm_live_secret_token_54321"
    # Little-endian "0011" (q3=0,q2=0,q1=1,q0=1) -> PravahaQ big-endian "1100"
    # Little-endian "1010" -> PravahaQ big-endian "0101"
    call_log = _install_fake_iqm_provider(
        monkeypatch,
        raw_counts={"0011": 320, "1010": 192},
        job_id="iqm-job-garnet-777",
    )
    ising = _sample_4q_ising()

    # Shot-cap guard triggers BEFORE provider connection
    capped = IQMRuntimeHardwareSession(
        api_token=secret,
        shots=4096,
        max_shots_cap=2048,
        live_hardware=True,
    )
    with pytest.raises(ValueError, match="max_shots_cap"):
        capped.solve(ising)
    assert len(call_log["provider_calls"]) == 0

    class _FakeInst:
        def __init__(self, name: str, qubits: tuple[int, ...]) -> None:
            self.operation = types.SimpleNamespace(name=name)
            self.qubits = qubits

    class _FakeCircuit:
        def __init__(self, n_qubits: int) -> None:
            self.num_qubits = n_qubits
            self.num_clbits = n_qubits
            self.cregs = ["c0"]
            self.measure_calls: list[tuple[list[int], list[int]]] = []
            self.measure_all_called = False
            self.data: list[Any] = [_FakeInst("cz", (0, 1)), _FakeInst("cz", (1, 2))]

        def measure(self, qargs: Any, cargs: Any) -> None:
            q_list = list(qargs)
            c_list = list(cargs)
            self.measure_calls.append((q_list, c_list))
            for q in q_list:
                self.data.append(_FakeInst("measure", (q,)))

        def measure_all(self, add_bits: bool = True) -> None:
            self.measure_all_called = True

        def depth(self) -> int:
            return 14

    import pravaha_q.solvers.iqm_runtime_hardware as iqm_mod

    monkeypatch.setattr(
        iqm_mod, "circuit_ir_to_qiskit", lambda ir: _FakeCircuit(ir.num_qubits)
    )
    fake_qiskit = types.ModuleType("qiskit")
    fake_qiskit.transpile = lambda qc, backend=None, optimization_level=3: qc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qiskit", fake_qiskit)

    # Valid live run
    live_sess = IQMRuntimeHardwareSession(
        api_token=secret,
        shots=512,
        max_shots_cap=2048,
        live_hardware=True,
    )
    res = live_sess.solve(ising)

    assert res.execution_mode == ExecutionMode.HARDWARE
    assert res.metadata["is_fallback"] is False
    assert res.metadata["job_id"] == "iqm-job-garnet-777"
    assert res.metadata["shots_received"] == 512
    assert res.bitstring_counts == {"1100": 320, "0101": 192}
    assert secret not in json.dumps(res.metadata)

    # Verify single classical register measurement on submitted circuit
    assert len(call_log["run_calls"]) == 1
    submitted_qc = call_log["run_calls"][0]["circuit"]
    assert len(submitted_qc.cregs) == 1
    assert submitted_qc.num_clbits == 4
    assert submitted_qc.measure_all_called is False
    assert submitted_qc.measure_calls == [([0, 1, 2, 3], [0, 1, 2, 3])]
    measure_ops = [
        inst for inst in submitted_qc.data if inst.operation.name == "measure"
    ]
    assert len(measure_ops) == 4


def test_iqm_smoke_cli_dual_flag_guard_and_dry_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("IQM_TOKEN", raising=False)
    monkeypatch.delenv("IQM_API_Key", raising=False)
    cli = _load_module("run_iqm_qpu_smoke_test", IQM_SMOKE_CLI_PATH)

    # --submit without --confirm-live-qpu MUST exit 2
    rc_blocked = cli.main(["--submit"])
    captured_err = capsys.readouterr().err
    assert rc_blocked == 2
    assert "confirm-live-qpu" in captured_err

    # Default --dry-run succeeds with 0 shots spent
    rc_dry = cli.main(["--dry-run"])
    captured_out = capsys.readouterr().out
    assert rc_dry == 0
    payload = json.loads(captured_out)
    assert payload["mode"] == "DRY_RUN"
    assert payload["shots_spent"] == 0
    assert payload["quantum_computer"] == "garnet"


def test_fig10_generation_in_tmp_path_and_main_tex_cross_checks(
    tmp_path: Path,
) -> None:
    builder = _load_module("pravahaq_paper_builder_b3", PAPER_BUILDER_PATH)
    fig = builder.generate_fig10_batch2_dense_mps_and_live_ibm_qpu(
        output_dir=tmp_path
    )
    plt.close(fig)

    pdf_out = tmp_path / "fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.pdf"
    png_out = tmp_path / "fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.png"
    assert pdf_out.exists() and pdf_out.stat().st_size > 5_000
    assert png_out.exists() and png_out.stat().st_size > 5_000

    # Cross-check exact numbers cited in paper/main.tex against committed JSONs
    tex = MAIN_TEX_PATH.read_text(encoding="utf-8")
    b2_summary = json.loads(
        (
            ROOT_DIR / "experiments" / "results" / "tyrone_runs_batch2" / "summary.json"
        ).read_text(encoding="utf-8")
    )
    b2_n24 = json.loads(
        (
            ROOT_DIR
            / "experiments"
            / "results"
            / "tyrone_runs_batch2"
            / "bfdcqo_n24_gpu.json"
        ).read_text(encoding="utf-8")
    )
    b2_n26 = json.loads(
        (
            ROOT_DIR
            / "experiments"
            / "results"
            / "tyrone_runs_batch2"
            / "bfdcqo_n26_gpu.json"
        ).read_text(encoding="utf-8")
    )
    b1_high_n = json.loads(
        (
            ROOT_DIR
            / "experiments"
            / "results"
            / "tyrone_runs"
            / "high_n_bfdcqo_scaling.json"
        ).read_text(encoding="utf-8")
    )
    qpu = json.loads(
        (
            ROOT_DIR
            / "experiments"
            / "results"
            / "qpu_runs"
            / "qpu_smoke_least_busy_20261208T080557Z.json"
        ).read_text(encoding="utf-8")
    )

    mps16 = {
        (int(r["max_bond_dim"]), str(r["backend_active"])): float(r["elapsed_ms"])
        for r in b2_summary["summary"]["gpu_scaling"]
        if r.get("engine") == "mps_dense" and int(r.get("num_qubits", 0)) == 16
    }
    mps_speedup_128 = mps16[(128, "numpy")] / mps16[(128, "cupy")]
    assert f"{mps_speedup_128:.2f}" == "22.03"

    cpu_n22_ms = next(
        float(r["elapsed_ms"])
        for r in b1_high_n["results"]
        if int(r["num_qubits"]) == 22 and r["backend"] == "numpy"
    )
    gpu_n22_b2_ms = next(
        float(r["elapsed_ms"])
        for r in b2_n24["results"]
        if int(r["num_qubits"]) == 22
    )
    n22_b2_speedup = cpu_n22_ms / gpu_n22_b2_ms
    assert f"{n22_b2_speedup:.2f}" == "21.33"

    n26_s = float(b2_n26["results"][0]["elapsed_ms"]) / 1000.0
    assert f"{n26_s:.2f}" == "29.76"

    pce_48v = next(
        float(r["mean_cost_f"])
        for r in b2_summary["summary"]["ablation"]
        if r["scale_label"] == "Large-Compressed-48V-6Q"
        and r["solver_id"] == "multistage_pce"
    )
    assert f"{pce_48v:.3f}" == "67.720"

    raw_qpu_f = float(qpu["raw_validation"]["operational_cost_f"])
    assert f"{raw_qpu_f:.3f}" == "7.167"
    assert qpu["job_id"] == "dcbrknco36ts73d685m0"
    assert qpu["metadata"]["backend"] == "ibm_marrakesh"

    required_tokens = [
        "fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.pdf",
        "dcbrknco36ts73d685m0",
        "ibm\\_marrakesh",
        "22.03",
        "21.33",
        "29.76",
        "67.720",
        "7.167",
    ]
    for token in required_tokens:
        assert token in tex, f"Expected verified Batch 3 token missing in main.tex: {token}"
