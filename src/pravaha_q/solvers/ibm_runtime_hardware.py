"""
IBM Quantum Runtime Hardware Adapter (Honest Status, Dry-Run Inspection & Live SamplerV2)
=========================================================================================
Checks for a real `IBM_QUANTUM_TOKEN`.
  - When credentials are unavailable:
      * `allow_simulator_fallback=False` -> returns `SolverStatus.UNKNOWN` with
        `hardware_status="UNAVAILABLE_NO_CREDENTIALS"`.
      * `allow_simulator_fallback=True` -> executes a local shot simulation and
        explicitly labels `execution_mode=ExecutionMode.SHOT_SIMULATION` and
        `metadata["is_fallback"] = True`.
  - When credentials are present and `live_hardware=False` (default):
      * Preserves safe offline simulation (`CREDENTIALS_DETECTED_OFFLINE_SIM`,
        `is_fallback=True`) so automated tests never spend QPU shots accidentally.
  - When credentials are present and `live_hardware=True`:
      * Enforces `shots <= max_shots_cap`.
      * Compiles canonical `QuantumCircuitIR` via `compile_paulihedral_schedule`,
        transpiles with `generate_preset_pass_manager(optimization_level=3)`,
        executes via `qiskit_ibm_runtime.SamplerV2`, and returns
        `execution_mode=ExecutionMode.HARDWARE` with `is_fallback=False` and real `job_id`.
  - `inspect_backend()` queries backend calibration & queue depth with 0 shots consumed.
  - Never logs, prints, or emits `api_token` in metadata or exceptions.
"""

from __future__ import annotations

import os
import time
from typing import Any

from pravaha_q.compiler.paulihedral_router import compile_paulihedral_schedule
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass
from pravaha_q.math_engine.validator import ScheduleValidity, SolverStatus
from pravaha_q.solvers.base import ExecutionMode, SolverResult
from pravaha_q.solvers.qiskit_adapter import (
    QiskitBFDCQOSolver,
    circuit_ir_to_qiskit,
)


def _extract_median_2q_error(backend: Any) -> float | None:
    """Safely extract median 2-qubit gate error from a Qiskit backend if exposed."""
    try:
        props = (
            backend.properties()
            if callable(getattr(backend, "properties", None))
            else None
        )
        if props is not None and hasattr(props, "gates"):
            errors: list[float] = []
            for gate in props.gates:
                qubits = getattr(gate, "qubits", ())
                if len(qubits) == 2:
                    for param in getattr(gate, "parameters", ()):
                        if getattr(param, "name", "") == "gate_error":
                            val = getattr(param, "value", None)
                            if val is not None:
                                errors.append(float(val))
            if errors:
                errors.sort()
                mid = len(errors) // 2
                return float(errors[mid])
    except (AttributeError, TypeError, ValueError):
        return None
    return None


def _extract_sampler_counts(pub_result: Any) -> dict[str, int]:
    """Extract bitstring count mapping from a SamplerV2 PubResult."""
    if hasattr(pub_result, "join_data") and callable(pub_result.join_data):
        joined = pub_result.join_data()
        if hasattr(joined, "get_counts") and callable(joined.get_counts):
            raw = joined.get_counts()
            return {str(k): int(v) for k, v in raw.items()}

    data = getattr(pub_result, "data", None)
    if data is not None:
        for attr in ("meas", "c", "cr"):
            reg = getattr(data, attr, None)
            if reg is not None and hasattr(reg, "get_counts"):
                raw = reg.get_counts()
                return {str(k): int(v) for k, v in raw.items()}
        if hasattr(data, "values") and callable(data.values):
            for reg in data.values():
                if hasattr(reg, "get_counts"):
                    raw = reg.get_counts()
                    return {str(k): int(v) for k, v in raw.items()}

    raise RuntimeError(
        "Unable to extract bitstring counts from SamplerV2 PubResult."
    )


def _normalize_bitstring(
    raw_key: str, num_qubits: int, *, reverse_endian: bool = True
) -> str:
    """
    Normalize a Qiskit bitstring key to length `num_qubits` of '0'/'1' characters.
    Qiskit `get_counts()` returns little-endian strings (`q_{n-1}...q_0`), whereas
    `IsingSpinGlass.evaluate_bitstring` indexes qubit 0 at position 0 (big-endian),
    so `reverse_endian=True` converts Qiskit counts into PravahaQ qubit order.
    """
    cleaned = raw_key.replace(" ", "").strip()
    if len(cleaned) > num_qubits:
        cleaned = cleaned[:num_qubits]
    elif len(cleaned) < num_qubits:
        cleaned = cleaned.zfill(num_qubits)
    return cleaned[::-1] if reverse_endian else cleaned


class IBMRuntimeHardwareSession:
    """IBM Quantum Runtime hardware adapter with opt-in live SamplerV2 execution."""

    def __init__(
        self,
        backend_name: str = "ibm_fez",
        shots: int = 4096,
        api_token: str | None = None,
        allow_simulator_fallback: bool = False,
        live_hardware: bool = False,
        channel: str = "ibm_quantum_platform",
        instance: str | None = None,
        max_shots_cap: int = 4096,
    ) -> None:
        self.backend_name = backend_name
        self.shots = int(shots)
        self.api_token = (
            api_token
            if api_token is not None
            else os.getenv("IBM_QUANTUM_TOKEN", "")
        ).strip()
        self.allow_simulator_fallback = allow_simulator_fallback
        self.live_hardware = bool(live_hardware)
        self.channel = channel
        resolved_instance = (
            instance
            if instance is not None
            else os.getenv("IBM_QUANTUM_INSTANCE", "").strip()
        )
        self.instance = resolved_instance or None
        self.max_shots_cap = int(max_shots_cap)

    def is_hardware_configured(self) -> bool:
        return bool(
            self.api_token
            and self.api_token != "your_ibm_quantum_platform_api_token_here"
        )

    def _connect_service(self) -> Any:
        """Instantiate QiskitRuntimeService without ever exposing the API token."""
        if not self.is_hardware_configured():
            raise RuntimeError(
                "IBM Quantum credentials are not configured (set IBM_QUANTUM_TOKEN)."
            )
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService
        except ImportError as exc:
            raise RuntimeError(
                'qiskit-ibm-runtime is not installed. Install with `pip install -e ".[quantum]"`.'
            ) from exc

        kwargs: dict[str, Any] = {
            "channel": self.channel,
            "token": self.api_token,
        }
        if self.instance:
            kwargs["instance"] = self.instance
        return QiskitRuntimeService(**kwargs)

    def _resolve_backend(self, service: Any, min_num_qubits: int = 1) -> Any:
        """Resolve an explicit backend name or pick the least-busy operational real QPU."""
        if self.backend_name.strip().lower() in ("", "auto", "least_busy"):
            return service.least_busy(
                operational=True,
                simulator=False,
                min_num_qubits=max(int(min_num_qubits), 1),
            )
        return service.backend(self.backend_name)

    def inspect_backend(self, min_num_qubits: int = 1) -> dict[str, Any]:
        """
        Connect via QiskitRuntimeService and inspect backend queue depth,
        qubit count, and calibration telemetry with ZERO QPU shots consumed.
        """
        service = self._connect_service()
        backend = self._resolve_backend(service, min_num_qubits=min_num_qubits)

        status = (
            backend.status()
            if callable(getattr(backend, "status", None))
            else None
        )
        pending_jobs = (
            getattr(status, "pending_jobs", None)
            if status is not None
            else None
        )
        operational = (
            getattr(status, "operational", None) if status is not None else None
        )
        status_msg = (
            getattr(status, "status_msg", None) if status is not None else None
        )
        num_qubits = getattr(backend, "num_qubits", None)
        backend_resolved_name = (
            backend.name
            if isinstance(getattr(backend, "name", None), str)
            else self.backend_name
        )

        return {
            "backend_name": backend_resolved_name,
            "channel": self.channel,
            "instance": self.instance,
            "num_qubits": int(num_qubits) if num_qubits is not None else None,
            "operational": bool(operational) if operational is not None else None,
            "pending_jobs": int(pending_jobs) if pending_jobs is not None else None,
            "status_msg": str(status_msg) if status_msg is not None else None,
            "median_2q_error": _extract_median_2q_error(backend),
            "shots_consumed": 0,
        }

    def solve(self, ising: IsingSpinGlass) -> SolverResult:
        start_t = time.perf_counter()
        n = ising.num_qubits

        if not self.is_hardware_configured():
            if not self.allow_simulator_fallback:
                exec_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
                return SolverResult(
                    solver_name=f"IBM-Runtime-{self.backend_name}",
                    sdk_name="Qiskit-IBM-Runtime",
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
                        "backend": self.backend_name,
                        "hardware_status": "UNAVAILABLE_NO_CREDENTIALS",
                        "is_fallback": False,
                    },
                )

            # Explicit fallback: clearly labeled as SHOT_SIMULATION with is_fallback=True
            sim_res = QiskitBFDCQOSolver(
                shots=self.shots,
                execution_mode=ExecutionMode.SHOT_SIMULATION,
            ).solve(ising)
            return SolverResult(
                solver_name=f"IBM-Runtime-{self.backend_name}-FallbackSim",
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
                    "requested_backend": self.backend_name,
                    "hardware_status": "FALLBACK_TO_SHOT_SIMULATION",
                    "is_fallback": True,
                },
            )

        if not self.live_hardware:
            # Credentials present but live_hardware=False keeps automated runs offline & safe
            sim_res = QiskitBFDCQOSolver(
                shots=self.shots,
                execution_mode=ExecutionMode.SHOT_SIMULATION,
            ).solve(ising)
            return SolverResult(
                solver_name=f"IBM-Runtime-{self.backend_name}",
                sdk_name="Qiskit-IBM-Runtime",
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
                    "backend": self.backend_name,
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

        pauli_rep = compile_paulihedral_schedule(ising, topology="heavy_hex")
        assert pauli_rep.optimized_ir is not None
        qc = circuit_ir_to_qiskit(pauli_rep.optimized_ir)
        if qc is None:
            raise RuntimeError(
                "Qiskit is required for live IBM Quantum Runtime execution."
            )

        if (
            hasattr(qc, "measure")
            and callable(qc.measure)
            and getattr(qc, "num_clbits", 0) >= n
        ):
            qc.measure(range(n), range(n))
        elif hasattr(qc, "measure_all") and callable(qc.measure_all):
            qc.measure_all(add_bits=False)

        try:
            from qiskit.transpiler.preset_passmanagers import (
                generate_preset_pass_manager,
            )
            from qiskit_ibm_runtime import SamplerV2
        except ImportError as exc:
            raise RuntimeError(
                "Both `qiskit` and `qiskit-ibm-runtime` are required for live hardware execution."
            ) from exc

        service = self._connect_service()
        backend = self._resolve_backend(service, min_num_qubits=n)
        resolved_backend_name = (
            backend.name
            if isinstance(getattr(backend, "name", None), str)
            else self.backend_name
        )
        pass_manager = generate_preset_pass_manager(
            optimization_level=3, backend=backend
        )
        transpiled_qc = pass_manager.run(qc)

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

        sampler = SamplerV2(mode=backend)
        job = sampler.run([transpiled_qc], shots=self.shots)
        job_id = str(job.job_id())
        pub_result = job.result()[0]
        raw_counts = _extract_sampler_counts(pub_result)

        counts: dict[str, int] = {}
        for raw_key, count in raw_counts.items():
            bstr = _normalize_bitstring(raw_key, n)
            counts[bstr] = counts.get(bstr, 0) + int(count)

        if not counts:
            raise RuntimeError(
                f"IBM Quantum Runtime job {job_id} returned empty bitstring counts."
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
            "requested_backend": self.backend_name,
            "channel": self.channel,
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
        if self.instance:
            metadata["instance"] = self.instance

        return SolverResult(
            solver_name=f"IBM-Runtime-{resolved_backend_name}",
            sdk_name="Qiskit-IBM-Runtime",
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
