"""
PravahaQ — IBM Quantum Runtime Smoke & Dry-Run CLI
==================================================
Safely inspects target IBM QPU availability, queue depth, and compiled BF-DCQO
circuit 2Q depth BEFORE spending any QPU shot budget.

Safety Protocol:
  - Defaults to `--dry-run` (0 QPU shots consumed).
  - Live hardware submission requires BOTH `--submit` AND `--confirm-live-qpu`.
  - Never prints, logs, or writes `IBM_QUANTUM_TOKEN` to stdout or JSON artifacts.

Examples:
  # Default safe dry-run (0 shots):
  python experiments/run_ibm_qpu_smoke.py --backend ibm_fez --dry-run

  # Live hardware submission (explicit dual-flag confirmation):
  python experiments/run_ibm_qpu_smoke.py --backend ibm_fez --shots 1024 --submit --confirm-live-qpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "PravahaQ IBM Quantum Runtime smoke inspector & shot-guarded live runner "
            "(defaults to --dry-run with 0 shots)."
        )
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Target IBM Quantum backend name or 'least_busy' (default: IBM_TARGET_BACKEND env or least_busy).",
    )
    parser.add_argument(
        "--channel",
        type=str,
        default="ibm_quantum_platform",
        help="QiskitRuntimeService channel (default: ibm_quantum_platform).",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Optional IBM Quantum CRN/instance (default: IBM_QUANTUM_INSTANCE env).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Shot budget for live run (guarded by --max-shots-cap; default: 1024).",
    )
    parser.add_argument(
        "--max-shots-cap",
        type=int,
        default=4096,
        help="Hard safety cap on QPU shots per submission (default: 4096).",
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=2,
        help="Number of compute nodes for the smoke coupled instance (default: 2).",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=3,
        help="Number of AI tasks for the smoke coupled instance (default: 3).",
    )
    parser.add_argument(
        "--num-power-states",
        type=int,
        default=1,
        help="Number of microgrid power modes (1 -> 6Q, 2 -> 10Q; default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic problem generation seed (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect backend and compile circuit with 0 QPU shots (default behavior).",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Request live QPU submission (requires --confirm-live-qpu).",
    )
    parser.add_argument(
        "--confirm-live-qpu",
        action="store_true",
        help="Explicit second safety flag confirming live QPU shot expenditure.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "experiments" / "results" / "qpu_runs",
        help="Directory for saving raw QPU run JSON artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    src_dir = str(ROOT_DIR / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from pravaha_q.compiler.paulihedral_router import compile_paulihedral_schedule
    from pravaha_q.domain.problem_generator import generate_coupled_problem
    from pravaha_q.math_engine.feasibility_repair import FeasibilityRepairEngine
    from pravaha_q.math_engine.hubo_builder import VaisheshikaHUBOCompiler
    from pravaha_q.math_engine.ising_spin_glass import hubo_to_ising
    from pravaha_q.math_engine.validator import ScheduleValidator
    from pravaha_q.solvers.ibm_runtime_hardware import IBMRuntimeHardwareSession

    _load_dotenv_if_available()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    backend_name = (
        args.backend
        or os.getenv("IBM_TARGET_BACKEND", "").strip()
        or "least_busy"
    )

    if args.submit and not args.confirm_live_qpu:
        print(
            "[ERROR] Live QPU submission blocked: pass BOTH --submit AND "
            "--confirm-live-qpu to authorize spending real QPU shots.",
            file=sys.stderr,
        )
        return 2

    is_live_submit = bool(args.submit and args.confirm_live_qpu)

    problem = generate_coupled_problem(
        num_nodes=args.num_nodes,
        num_tasks=args.num_tasks,
        num_power_states=args.num_power_states,
        seed=args.seed,
        name=f"IBM-Smoke-{args.num_nodes}N-{args.num_tasks}T-{args.num_power_states}R",
    )
    hubo = VaisheshikaHUBOCompiler(enable_cubic_terms=False).compile(problem)
    ising = hubo_to_ising(hubo)
    pauli_rep = compile_paulihedral_schedule(ising, topology="heavy_hex")
    assert pauli_rep.optimized_ir is not None

    session = IBMRuntimeHardwareSession(
        backend_name=backend_name,
        shots=args.shots,
        allow_simulator_fallback=False,
        live_hardware=is_live_submit,
        channel=args.channel,
        instance=args.instance,
        max_shots_cap=args.max_shots_cap,
    )

    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": "LIVE_SUBMIT" if is_live_submit else "DRY_RUN",
        "backend_requested": backend_name,
        "channel": args.channel,
        "instance": "REDACTED_BY_CLI" if session.instance else None,
        "credentials_configured": session.is_hardware_configured(),
        "problem_name": problem.name,
        "num_qubits": ising.num_qubits,
        "ir_1q_gates": pauli_rep.optimized_ir.count_1q_gates(),
        "ir_2q_gates": pauli_rep.post_cancellation_cx_count,
        "routed_2q_gates": pauli_rep.total_routed_2q_gates,
        "ir_depth": pauli_rep.optimized_ir.depth(),
        "estimated_shot_budget": args.shots,
        "max_shots_cap": args.max_shots_cap,
        "shots_spent": 0,
    }

    if not is_live_submit:
        if session.is_hardware_configured():
            try:
                summary["backend_inspection"] = session.inspect_backend(
                    min_num_qubits=ising.num_qubits
                )
            except RuntimeError as exc:
                summary["backend_inspection_error"] = str(exc)
        else:
            summary["backend_inspection"] = {
                "status": "SKIPPED_NO_CREDENTIALS",
                "shots_consumed": 0,
            }

        print(json.dumps(summary, indent=2))
        return 0

    # Live QPU execution path (both --submit and --confirm-live-qpu verified)
    solver_res = session.solve(ising)
    validator = ScheduleValidator(problem)
    raw_val = validator.validate(solver_res.best_bitstring)
    repair = FeasibilityRepairEngine(problem, hubo).repair_and_decode(
        solver_res.best_bitstring
    )

    summary["shots_spent"] = int(solver_res.metadata.get("shots_received", args.shots))
    summary["job_id"] = solver_res.metadata.get("job_id")
    summary["execution_mode"] = solver_res.execution_mode.value
    summary["execution_time_ms"] = solver_res.execution_time_ms
    summary["best_bitstring"] = solver_res.best_bitstring
    summary["best_energy"] = solver_res.best_energy
    summary["expectation_energy"] = solver_res.expectation_energy
    summary["bitstring_counts"] = solver_res.bitstring_counts
    meta_clean = dict(solver_res.metadata)
    if meta_clean.get("instance"):
        meta_clean["instance"] = "REDACTED_BY_CLI"
    summary["metadata"] = meta_clean
    summary["raw_validation"] = {
        "is_valid": raw_val.is_valid,
        "operational_cost_f": raw_val.operational_cost_f,
    }
    summary["repaired_validation"] = {
        "repaired_bitstring": repair.repaired_bitstring,
        "is_feasible": repair.is_feasible,
        "repaired_operational_cost_f": repair.repaired_operational_cost_f,
        "hamming_distance": repair.hamming_distance,
        "solver_status": repair.solver_status.value,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = args.output_dir / f"qpu_smoke_{backend_name}_{ts_tag}.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[+] Saved live QPU smoke artifact to: {out_file}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
