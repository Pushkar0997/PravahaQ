"""
PravahaQ — IQM Resonance QPU Smoke & Dry-Run CLI
================================================
Safely inspects target IQM Resonance QPU metadata (e.g., 20Q IQM Garnet) and
compiled BF-DCQO circuit 2Q depth BEFORE spending any IQM Resonance credits.

Safety Protocol:
  - Defaults to `--dry-run` (0 IQM credits / 0 QPU shots consumed).
  - Live hardware submission requires BOTH `--submit` AND `--confirm-live-qpu`.
  - Never prints, logs, or writes `IQM_TOKEN` / `IQM_API_Key` to stdout or JSON artifacts.

Examples:
  # Default safe dry-run (0 credits):
  python experiments/run_iqm_qpu_smoke.py --quantum-computer garnet --dry-run

  # Live hardware submission (explicit dual-flag confirmation):
  python experiments/run_iqm_qpu_smoke.py --quantum-computer garnet --shots 512 --submit --confirm-live-qpu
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
            "PravahaQ IQM Resonance smoke inspector & shot-guarded live runner "
            "(defaults to --dry-run with 0 credits)."
        )
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="IQM Resonance server URL (default: IQM_SERVER_URL env or https://resonance.meetiqm.com/).",
    )
    parser.add_argument(
        "--quantum-computer",
        type=str,
        default=None,
        help="Target IQM quantum computer alias (default: IQM_QUANTUM_COMPUTER env or garnet).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=512,
        help="Shot budget for live run (guarded by --max-shots-cap; default: 512).",
    )
    parser.add_argument(
        "--max-shots-cap",
        type=int,
        default=2048,
        help="Hard safety cap on QPU shots per submission (default: 2048).",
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
        help="Inspect IQM backend and compile circuit with 0 credits (default behavior).",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Request live IQM QPU submission (requires --confirm-live-qpu).",
    )
    parser.add_argument(
        "--confirm-live-qpu",
        action="store_true",
        help="Explicit second safety flag confirming live IQM QPU credit expenditure.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "experiments" / "results" / "qpu_runs",
        help="Directory for saving sanitized IQM QPU run JSON artifacts.",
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
    from pravaha_q.solvers.iqm_runtime_hardware import IQMRuntimeHardwareSession

    _load_dotenv_if_available()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    server_url = (
        args.server_url
        or os.getenv("IQM_SERVER_URL", "").strip()
        or "https://resonance.meetiqm.com/"
    )
    quantum_computer = (
        args.quantum_computer
        or os.getenv("IQM_QUANTUM_COMPUTER", "").strip()
        or "garnet"
    )

    if args.submit and not args.confirm_live_qpu:
        print(
            "[ERROR] Live IQM QPU submission blocked: pass BOTH --submit AND "
            "--confirm-live-qpu to authorize spending real IQM Resonance credits.",
            file=sys.stderr,
        )
        return 2

    is_live_submit = bool(args.submit and args.confirm_live_qpu)

    problem = generate_coupled_problem(
        num_nodes=args.num_nodes,
        num_tasks=args.num_tasks,
        num_power_states=args.num_power_states,
        seed=args.seed,
        name=f"IQM-Smoke-{args.num_nodes}N-{args.num_tasks}T-{args.num_power_states}R",
    )
    hubo = VaisheshikaHUBOCompiler(enable_cubic_terms=False).compile(problem)
    ising = hubo_to_ising(hubo)
    pauli_rep = compile_paulihedral_schedule(ising, topology="planar_grid")
    assert pauli_rep.optimized_ir is not None

    session = IQMRuntimeHardwareSession(
        quantum_computer=quantum_computer,
        shots=args.shots,
        server_url=server_url,
        allow_simulator_fallback=False,
        live_hardware=is_live_submit,
        max_shots_cap=args.max_shots_cap,
    )

    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": "LIVE_SUBMIT" if is_live_submit else "DRY_RUN",
        "provider": "iqm_resonance",
        "server_url": server_url,
        "quantum_computer": quantum_computer,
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
                "credits_consumed": 0,
            }

        print(json.dumps(summary, indent=2))
        return 0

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
    summary["metadata"] = dict(solver_res.metadata)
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
    out_file = args.output_dir / f"iqm_smoke_{quantum_computer}_{ts_tag}.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[+] Saved live IQM QPU smoke artifact to: {out_file}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
