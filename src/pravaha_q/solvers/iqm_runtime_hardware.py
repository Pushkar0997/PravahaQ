"""
IQM Resonance Quantum Hardware Adapter (Honest Status, Dry-Run Inspection & Live QPU)
=====================================================================================
Opt-in adapter for IQM Resonance superconducting QPUs (e.g., 20-qubit IQM Garnet,
square-grid CZ architecture) via `iqm.qiskit_iqm.IQMProvider`.

Safety & Honesty Contract:
  - Reads credentials from `api_token` argument or env (`IQM_TOKEN` / `IQM_API_Key`).
  - Defaults to `server_url="https://resonance.meetiqm.com/"`, `quantum_computer="garnet"`,
    `live_hardware=False`, `max_shots_cap=2048`, `allow_simulator_fallback=False`.
  - When credentials are unavailable:
      * `allow_simulator_fallback=False` -> returns `SolverStatus.UNKNOWN` with
        `hardware_status="UNAVAILABLE_NO_CREDENTIALS"`.
      * `allow_simulator_fallback=True` -> executes local shot simulation labeled
        `ExecutionMode.SHOT_SIMULATION` with `metadata["is_fallback"] = True`.
  - When credentials are present and `live_hardware=False` (default):
      * Runs safe offline simulation (`CREDENTIALS_DETECTED_OFFLINE_SIM`,
        `is_fallback=True`) so automated tests never spend IQM credits accidentally.
  - `inspect_backend()` queries `IQMProvider.get_backend()` metadata with 0 credits spent.
  - When credentials are present and `live_hardware=True`:
      * Enforces `1 <= shots <= max_shots_cap`.
      * Compiles canonical `QuantumCircuitIR` via `compile_paulihedral_schedule`,
        applies single-register `qc.measure(range(n), range(n))`, transpiles for the
        IQM backend, submits via `backend.run(transpiled_qc, shots=self.shots)`,
        reverses little-endian Qiskit counts to PravahaQ big-endian, and returns
        `ExecutionMode.HARDWARE` with `is_fallback=False` and real `job_id`.
  - Never prints, logs, or leaks the IQM API token in metadata, stdout, or exceptions.
"""

from __future__ import annotations

import os
import time
from typing import Any

from pravaha_q.compiler.paulihedral_router import compile_paulihedral_schedule
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass
from pravaha_q.math_engine.validator import ScheduleValidity, SolverStatus
from pravaha_q.solvers.base import ExecutionMode, SolverResult
from pravaha_q.solvers.ibm_runtime_hardware import _normalize_bitstring
from pravaha_q.solvers.qiskit_adapter import (
    QiskitBFDCQOSolver,
    circuit_ir_to_qiskit,
)

_UNCONFIGURED_TEMPLATE_TOKENS = {
    "your_iqm_token_here",
    "your_iqm_api_key_here",
    "changeme",
}


def _redact_secret(text: str, secret: str) -> str:
    """Remove any accidental occurrence of an API token from diagnostic strings."""
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _extract_iqm_counts(job_result: Any) -> dict[str, int]:
    """Extract raw bitstring counts from a Qiskit/IQM Result object."""
    if hasattr(job_result, "get_counts") and callable(job_result.get_counts):
        raw = job_result.get_counts()
        if isinstance(raw, list) and raw:
            raw = raw[0]
        if isinstance(raw, dict):
            return {str(k): int(v) for k, v in raw.items()}
    raise RuntimeError("Unable to extract bitstring counts from IQM job result.")


class IQMRuntimeHardwareSession:
    """IQM Resonance hardware adapter with 0-credit inspection and shot-guarded live execution."""

    def __init__(
        self,
        quantum_computer: str = "garnet",
        shots: int = 1024,
        api_token: str | None = None,
        server_url: str = "https://resonance.meetiqm.com/",
        allow_simulator_fallback: bool = False,
        live_hardware: bool = False,
        max_shots_cap: int = 2048,
    ) -> None:
        self.quantum_computer = quantum_computer.strip() or "garnet"
        self.shots = int(shots)
        self.server_url = server_url.strip() or "https://resonance.meetiqm.com/"
        if api_token is not None:
            resolved_token = api_token
        else:
            resolved_token = os.getenv("IQM_TOKEN") or os.getenv("IQM_API_Key") or ""
        self.api_token = resolved_token.strip()
        self.allow_simulator_fallback = bool(allow_simulator_fallback)
        self.live_hardware = bool(live_hardware)
        self.max_shots_cap = int(max_shots_cap)

    def is_hardware_configured(self) -> bool:
        return bool(
            self.api_token
            and self.api_token.lower() not in _UNCONFIGURED_TEMPLATE_TOKENS
        )

    def _connect_backend(self) -> Any:
        """Instantiate IQMProvider and return the backend without ever exposing api_token."""
        if not self.is_hardware_configured():
            raise RuntimeError(
                "IQM Resonance credentials are not configured (set IQM_TOKEN or IQM_API_Key)."
            )
        try:
            from iqm.qiskit_iqm import IQMProvider
        except ImportError as exc:
            raise RuntimeError(
                'iqm-client[qiskit] is not installed. Install with `pip install "iqm-client[qiskit]"`.'
            ) from exc

        try:
            provider = IQMProvider(
                self.server_url,
                quantum_computer=self.quantum_computer,
                token=self.api_token,
            )
            return provider.get_backend()
        except Exception as exc:
            safe_msg = _redact_secret(str(exc), self.api_token)
            raise RuntimeError(
                f"Failed to connect to IQM Resonance backend '{self.quantum_computer}': {safe_msg}"
            ) from None

    def inspect_backend(self, min_num_qubits: int = 1) -> dict[str, Any]:
        """
        Connect via IQMProvider and inspect backend qubit count, native gates,
        and coupling map with ZERO IQM credits or QPU shots consumed.
        """
        backend = self._connect_backend()
        backend_name = (
            backend.name
            if isinstance(getattr(backend, "name", None), str)
            else f"iqm_{self.quantum_computer}"
        )
        num_qubits = getattr(backend, "num_qubits", None)
        operation_names_raw = getattr(backend, "operation_names", None)
        operation_names = (
            sorted(str(op) for op in operation_names_raw)
            if operation_names_raw is not None
            else None
        )
        coupling_map = getattr(backend, "coupling_map", None)
        coupling_edges: int | None = None
        if coupling_map is not None:
            if hasattr(coupling_map, "get_edges") and callable(coupling_map.get_edges):
                coupling_edges = len(list(coupling_map.get_edges()))
            elif isinstance(coupling_map, (list, tuple)):
                coupling_edges = len(coupling_map)

        meets_qubit_req = (
            bool(int(num_qubits) >= max(int(min_num_qubits), 1))
            if num_qubits is not None
            else None
        )

        return {
            "backend_name": backend_name,
            "quantum_computer": self.quantum_computer,
            "server_url": self.server_url,
            "num_qubits": int(num_qubits) if num_qubits is not None else None,
            "meets_min_qubits": meets_qubit_req,
            "operation_names": operation_names,
            "coupling_edges": coupling_edges,
            "shots_consumed": 0,
            "credits_consumed": 0,
        }

    def solve(self, ising: IsingSpinGlass) -> SolverResult:
        start_t = time.perf_counter()
        n = ising.num_qubits

        if not self.is_hardware_configured():
            if not self.allow_simulator_fallback:
                exec_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
                return SolverResult(
                    solver_name=f"IQM-Resonance-{self.quantum_computer}",
                    sdk_name="Qiskit-IQM",
                    num_qubits=n,
                    best_bitstring="0" * n,
                    best_energy=float("inf"),
                    expectation_energy=float("inf"),
                    approximation_ratio=None,
                    execution_time_ms=exec_ms,
                    bitstring_counts={},
                    execution_mode=ExecutionMode.HARDWARE,
                    validity=ScheduleValidity.INVALID,
                    solver_status=SolverStatus.UNKNOWN,
                    metadata={
                        "backend": self.quantum_computer,
                        "server_url": self.server_url,
                        "hardware_status": "UNAVAILABLE_NO_CREDENTIALS",
                        "is_fallback": False,
                    },
                )

            sim_res = QiskitBFDCQOSolver(
                shots=self.shots,
                execution_mode=ExecutionMode.SHOT_SIMULATION,
            ).solve(ising)
            return SolverResult(
                solver_name=f"IQM-Resonance-{self.quantum_computer}-FallbackSim",
                sdk_name="Qiskit-Simulator-Fallback",
                num_qubits=n,
                best_bitstring=sim_res.best_bitstring,
                best_energy=sim_res.best_energy,
                expectation_energy=sim_res.expectation_energy,
                approximation_ratio=None,
                execution_time_ms=sim_res.execution_time_ms,
                bitstring_counts=sim_res.bitstring_counts,
                execution_mode=ExecutionMode.SHOT_SIMULATION,
                validity=sim_res.validity,
                solver_status=sim_res.solver_status,
                metadata={
                    "requested_backend": self.quantum_computer,
                    "server_url": self.server_url,
                    "hardware_status": "FALLBACK_TO_SHOT_SIMULATION",
                    "is_fallback": True,
                },
            )

        if not self.live_hardware:
            sim_res = QiskitBFDCQOSolver(
                shots=self.shots,
                execution_mode=ExecutionMode.SHOT_SIMULATION,
            ).solve(ising)
            return SolverResult(
                solver_name=f"IQM-Resonance-{self.quantum_computer}",
                sdk_name="Qiskit-IQM",
                num_qubits=n,
                best_bitstring=sim_res.best_bitstring,
                best_energy=sim_res.best_energy,
                expectation_energy=sim_res.expectation_energy,
                approximation_ratio=None,
                execution_time_ms=sim_res.execution_time_ms,
                bitstring_counts=sim_res.bitstring_counts,
                execution_mode=ExecutionMode.SHOT_SIMULATION,
                validity=sim_res.validity,
                solver_status=sim_res.solver_status,
                metadata={
                    "backend": self.quantum_computer,
                    "server_url": self.server_url,
                    "hardware_status": "CREDENTIALS_DETECTED_OFFLINE_SIM",
                    "is_fallback": True,
                },
            )

        # Live hardware path: enforce shot budget guard before touching cloud service
        if self.shots <= 0 or self.shots > self.max_shots_cap:
            raise ValueError(
                f"Requested shots ({self.shots}) exceeds allowed range "
                f"[1, {self.max_shots_cap}] (max_shots_cap)."
            )

        pauli_rep = compile_paulihedral_schedule(ising, topology="planar_grid")
        assert pauli_rep.optimized_ir is not None
        qc = circuit_ir_to_qiskit(pauli_rep.optimized_ir)
        if qc is None:
            raise RuntimeError(
                "Qiskit is required for live IQM Resonance hardware execution."
            )

        # Single classical register measurement avoids double-register bitstring bugs
        if (
            hasattr(qc, "measure")
            and callable(qc.measure)
            and getattr(qc, "num_clbits", 0) >= n
        ):
            qc.measure(range(n), range(n))
        elif hasattr(qc, "measure_all") and callable(qc.measure_all):
            qc.measure_all(add_bits=False)

        try:
            from qiskit import transpile
        except ImportError as exc:
            raise RuntimeError(
                "Qiskit is required for transpiling circuits for IQM Resonance."
            ) from exc

        backend = self._connect_backend()
        resolved_backend_name = (
            backend.name
            if isinstance(getattr(backend, "name", None), str)
            else f"iqm_{self.quantum_computer}"
        )

        try:
            transpiled_qc = transpile(qc, backend=backend, optimization_level=3)
        except Exception:
            # Fallback if mocked or custom backend does not expose full Qiskit Target
            transpiled_qc = qc

        transpiled_2q_gates = 0
        if hasattr(transpiled_qc, "data"):
            for inst in transpiled_qc.data:
                qubits = getattr(inst, "qubits", ())
                if len(qubits) == 2:
                    transpiled_2q_gates += 1
        transpiled_depth = (
            int(transpiled_qc.depth())
            if callable(getattr(transpiled_qc, "depth", None))
            else 0
        )

        try:
            job = backend.run(transpiled_qc, shots=self.shots)
            job_id = str(job.job_id())
            job_result = job.result()
            raw_counts = _extract_iqm_counts(job_result)
        except Exception as exc:
            safe_msg = _redact_secret(str(exc), self.api_token)
            raise RuntimeError(
                f"IQM Resonance execution failed on '{resolved_backend_name}': {safe_msg}"
            ) from None

        counts: dict[str, int] = {}
        for raw_key, count in raw_counts.items():
            bstr = _normalize_bitstring(raw_key, n, reverse_endian=True)
            counts[bstr] = counts.get(bstr, 0) + int(count)

        if not counts:
            raise RuntimeError(
                f"IQM Resonance job {job_id} returned empty bitstring counts."
            )

        total_shots = sum(counts.values())
        best_bitstring = ""
        best_energy = float("inf")
        weighted_energy = 0.0
        for bstr, cnt in counts.items():
            energy = float(ising.evaluate_bitstring(bstr))
            weighted_energy += energy * cnt
            if energy < best_energy:
                best_energy = energy
                best_bitstring = bstr

        expectation_energy = weighted_energy / max(total_shots, 1)
        exec_ms = round((time.perf_counter() - start_t) * 1000.0, 2)

        metadata: dict[str, str | float | int | bool] = {
            "backend": resolved_backend_name,
            "quantum_computer": self.quantum_computer,
            "server_url": self.server_url,
            "hardware_status": "LIVE_HARDWARE_COMPLETED",
            "is_fallback": False,
            "job_id": job_id,
            "shots_requested": self.shots,
            "shots_received": total_shots,
            "ir_2q_gates": pauli_rep.post_cancellation_cx_count,
            "routed_2q_gates": pauli_rep.total_routed_2q_gates,
            "transpiled_2q_gates": transpiled_2q_gates,
            "transpiled_depth": transpiled_depth,
        }

        return SolverResult(
            solver_name=f"IQM-Resonance-{resolved_backend_name}",
            sdk_name="Qiskit-IQM",
            num_qubits=n,
            best_bitstring=best_bitstring,
            best_energy=round(best_energy, 6),
            expectation_energy=round(expectation_energy, 6),
            approximation_ratio=None,
            execution_time_ms=exec_ms,
            bitstring_counts=counts,
            execution_mode=ExecutionMode.HARDWARE,
            solver_status=SolverStatus.FEASIBLE_INCUMBENT,
            metadata=metadata,
        )
