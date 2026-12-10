"""
PravahaQ Command-Line Interface (`pravaha-q`)
=============================================
Supports two researcher-ready subcommands:
  - `optimize`: Run BF-DCQO, Multistage PCE, IQO-BnB, or MPS across
    `edge_ai`, `portfolio`, `maxcut`, or custom `json` HUBO instances,
    with optional CVaR / Richardson ZNE+CVaR mitigation and JSON export.
  - `compile`: Compile a coupled HUBO to Paulihedral-optimized OpenQASM 3.0
    or NVIDIA CUDA-Q kernel source for `heavy_hex`, `grid`, or `all_to_all`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pravaha_q.compiler import (
    circuit_ir_to_cudaq_kernel,
    circuit_ir_to_openqasm3,
    compile_paulihedral_schedule,
)
from pravaha_q.domain.generic_hubo import (
    build_maxcut_hubo,
    build_portfolio_hubo,
    evaluate_maxcut_bitstring,
    evaluate_portfolio_bitstring,
    generate_sample_maxcut,
    generate_sample_portfolio,
    load_hubo_from_json,
)
from pravaha_q.domain.problem_generator import generate_coupled_problem
from pravaha_q.math_engine.feasibility_repair import FeasibilityRepairEngine
from pravaha_q.math_engine.hubo_builder import VaisheshikaHUBOCompiler
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass, hubo_to_ising
from pravaha_q.mitigation import (
    QPUCalibrationProfile,
    apply_depolarizing_noise_to_probs,
    compute_cvar_expectation,
    richardson_zero_noise_extrapolation,
)
from pravaha_q.sdk.client import PravahaClient


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pravaha-q",
        description="PravahaQ v0.1.0 — Domain-Agnostic 3-Body HUBO & Quantum Optimization CLI",
    )
    subparsers = parser.add_subparsers(dest="command")

    opt = subparsers.add_parser(
        "optimize",
        help="Solve an Edge-AI/Microgrid, Portfolio, Max-Cut, or custom JSON HUBO instance.",
    )
    opt.add_argument(
        "--domain",
        choices=("edge_ai", "portfolio", "maxcut", "json"),
        default="edge_ai",
        help="Problem domain (default: edge_ai).",
    )
    opt.add_argument("--nodes", type=int, default=2, help="Number of nodes (edge_ai/maxcut; default: 2).")
    opt.add_argument("--tasks", type=int, default=3, help="Number of AI tasks (edge_ai; default: 3).")
    opt.add_argument("--power-states", type=int, default=1, help="Number of microgrid power modes (default: 1).")
    opt.add_argument("--assets", type=int, default=6, help="Number of portfolio assets (default: 6).")
    opt.add_argument("--budget", type=int, default=3, help="Portfolio cardinality cap K (default: 3).")
    opt.add_argument("--input-json", type=Path, default=None, help="Path to custom HUBO JSON (for --domain json).")
    opt.add_argument(
        "--algorithm",
        choices=("bf_dcqo", "pce", "iqo_bnb", "mps"),
        default="bf_dcqo",
        help="Optimization algorithm (default: bf_dcqo).",
    )
    opt.add_argument(
        "--sdk",
        choices=("qiskit", "pennylane", "cirq", "native"),
        default="qiskit",
        help="Execution SDK backend (default: qiskit).",
    )
    opt.add_argument("--qubits", type=int, default=None, help="Physical qubits for PCE compression.")
    opt.add_argument("--shots", type=int, default=512, help="Shot budget for sampling solvers (default: 512).")
    opt.add_argument(
        "--mitigation",
        choices=("none", "cvar", "zne_cvar"),
        default="none",
        help="Optional post-processing error mitigation (default: none).",
    )
    opt.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    opt.add_argument("--json-out", type=Path, default=None, help="Optional path to write structured JSON output.")

    comp = subparsers.add_parser(
        "compile",
        help="Compile a HUBO instance into Paulihedral-optimized OpenQASM 3.0 or CUDA-Q kernel source.",
    )
    comp.add_argument("--nodes", type=int, default=2, help="Number of compute nodes (default: 2).")
    comp.add_argument("--tasks", type=int, default=3, help="Number of AI tasks (default: 3).")
    comp.add_argument("--power-states", type=int, default=1, help="Number of microgrid power modes (default: 1).")
    comp.add_argument(
        "--target",
        choices=("openqasm3", "cudaq"),
        default="openqasm3",
        help="Target IR export format (default: openqasm3).",
    )
    comp.add_argument(
        "--topology",
        choices=("heavy_hex", "grid", "all_to_all"),
        default="heavy_hex",
        help="Hardware coupling topology (default: heavy_hex).",
    )
    comp.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    comp.add_argument("--out", type=Path, default=None, help="Optional file path to save compiled output.")

    return parser


def _compute_mitigation_summary(
    mitigation: str,
    ising: IsingSpinGlass,
    bitstring_counts: dict[str, int],
    expectation_energy: float,
) -> dict[str, Any]:
    if mitigation == "none":
        return {"mode": "none"}

    counts = bitstring_counts or {"0" * ising.num_qubits: 1}
    cvar_val = compute_cvar_expectation(
        counts, ising.evaluate_bitstring, alpha=0.20
    )
    if mitigation == "cvar":
        return {
            "mode": "cvar",
            "cvar_alpha": 0.20,
            "cvar_expectation": round(float(cvar_val), 6),
        }

    # zne_cvar: Richardson extrapolation across fold factors (1, 3, 5)
    if ising.num_qubits <= 12:
        profile = QPUCalibrationProfile(
            gate_1q_error=0.0005,
            gate_2q_error=0.002,
            readout_error=0.005,
        )
        dim = 1 << ising.num_qubits
        probs = [0.0] * dim
        total = max(sum(counts.values()), 1)
        for bstr, cnt in counts.items():
            if len(bstr) == ising.num_qubits:
                probs[int(bstr, 2)] += cnt / total
        import numpy as np

        prob_vec = np.asarray(probs, dtype=np.float64)
        energies = np.array(
            [ising.evaluate_bitstring(format(idx, f"0{ising.num_qubits}b")) for idx in range(dim)],
            dtype=np.float64,
        )
        scales = (1.0, 3.0, 5.0)
        folded_vals = []
        for s in scales:
            noisy_p = apply_depolarizing_noise_to_probs(
                probs=prob_vec,
                num_qubits=ising.num_qubits,
                error_rate=min(0.45, profile.gate_2q_error * s),
            )
            folded_vals.append(float(np.dot(noisy_p, energies)))
        zne_val = richardson_zero_noise_extrapolation(scales, tuple(folded_vals))
    else:
        scales = (1.0, 3.0, 5.0)
        zne_val = float(cvar_val)
        folded_vals = [float(expectation_energy), float(expectation_energy), float(expectation_energy)]

    return {
        "mode": "zne_cvar",
        "cvar_alpha": 0.20,
        "cvar_expectation": round(float(cvar_val), 6),
        "zne_scale_factors": list(scales),
        "zne_extrapolated_expectation": round(float(zne_val), 6),
        "folded_expectations": [round(v, 6) for v in folded_vals],
    }


def _run_optimize(args: argparse.Namespace) -> int:
    client = PravahaClient(default_sdk=args.sdk)
    domain_report: dict[str, Any] = {}

    if args.domain == "edge_ai":
        prob = generate_coupled_problem(
            num_nodes=args.nodes,
            num_tasks=args.tasks,
            num_power_states=args.power_states,
            seed=args.seed,
        )
        hubo = VaisheshikaHUBOCompiler().compile(prob)
        ising = hubo_to_ising(hubo)
        res = client.solve_ising(
            ising,
            algorithm=args.algorithm,
            sdk=args.sdk,
            num_qubits=args.qubits,
            shots=args.shots,
            seed=args.seed,
        )
        repair = FeasibilityRepairEngine(prob, hubo).repair_and_decode(res.best_bitstring)
        domain_report = {
            "problem_name": prob.name,
            "num_variables": hubo.num_variables,
            "repaired_bitstring": repair.repaired_bitstring,
            "is_feasible": repair.is_feasible,
            "operational_cost_f": round(float(repair.repaired_operational_cost_f), 6),
            "hamming_distance": repair.hamming_distance,
        }
    elif args.domain == "portfolio":
        mu, cov, budget_k, triads = generate_sample_portfolio(
            num_assets=args.assets,
            budget_k=args.budget,
            seed=args.seed,
        )
        inst = build_portfolio_hubo(
            expected_returns=mu,
            covariance_matrix=cov,
            budget_k=budget_k,
            cubic_sector_triads=triads,
        )
        ising = hubo_to_ising(inst.hubo)
        res = client.solve_ising(
            ising,
            algorithm=args.algorithm,
            sdk=args.sdk,
            num_qubits=args.qubits,
            shots=args.shots,
            seed=args.seed,
        )
        metrics = evaluate_portfolio_bitstring(
            res.best_bitstring,
            expected_returns=mu,
            covariance_matrix=cov,
            budget_k=budget_k,
            cubic_sector_triads=triads,
        )
        domain_report = {
            "problem_name": inst.name,
            "num_assets": int(args.assets),
            "budget_k": budget_k,
            "selected_assets": list(metrics.selected_assets),
            "selected_count": metrics.selected_count,
            "is_valid": metrics.is_valid,
            "expected_return": metrics.expected_return,
            "portfolio_variance": metrics.portfolio_variance,
            "cubic_penalty_value": metrics.cubic_penalty_value,
            "objective_value": metrics.objective_value,
        }
    elif args.domain == "maxcut":
        num_vertices = max(2, int(args.nodes))
        edges = generate_sample_maxcut(num_nodes=num_vertices, seed=args.seed)
        inst = build_maxcut_hubo(num_nodes=num_vertices, edges=edges)
        ising = hubo_to_ising(inst.hubo)
        res = client.solve_ising(
            ising,
            algorithm=args.algorithm,
            sdk=args.sdk,
            num_qubits=args.qubits,
            shots=args.shots,
            seed=args.seed,
        )
        cut_val = evaluate_maxcut_bitstring(res.best_bitstring, edges)
        domain_report = {
            "problem_name": inst.name,
            "num_nodes": num_vertices,
            "num_edges": len(edges),
            "cut_weight": cut_val,
        }
    else:  # json
        if args.input_json is None:
            print("[ERROR] --input-json is required when --domain json.", file=sys.stderr)
            return 2
        inst = load_hubo_from_json(args.input_json)
        ising = hubo_to_ising(inst.hubo)
        res = client.solve_ising(
            ising,
            algorithm=args.algorithm,
            sdk=args.sdk,
            num_qubits=args.qubits,
            shots=args.shots,
            seed=args.seed,
        )
        domain_report = {
            "problem_name": inst.name,
            "num_variables": inst.hubo.num_variables,
            "hubo_energy": round(float(inst.hubo.evaluate(res.best_bitstring)), 6),
        }

    mit_summary = _compute_mitigation_summary(
        args.mitigation, ising, res.bitstring_counts, res.expectation_energy
    )

    payload: dict[str, Any] = {
        "command": "optimize",
        "domain": args.domain,
        "algorithm": args.algorithm,
        "sdk": args.sdk,
        "solver_name": res.solver_name,
        "execution_mode": res.execution_mode.value,
        "num_qubits_executed": res.num_qubits,
        "best_bitstring": res.best_bitstring,
        "best_energy": res.best_energy,
        "expectation_energy": res.expectation_energy,
        "execution_time_ms": res.execution_time_ms,
        "mitigation": mit_summary,
        "domain_metrics": domain_report,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"[+] PravahaQ optimize ({args.domain} | {args.algorithm} | {args.sdk}) | "
        f"Best: {res.best_bitstring} | Energy: {res.best_energy:.6f} | "
        f"Time: {res.execution_time_ms:.2f}ms"
    )
    if args.mitigation != "none":
        print(f"    Mitigation ({args.mitigation}): {json.dumps(mit_summary)}")
    print(f"    Domain Metrics: {json.dumps(domain_report)}")
    return 0


def _run_compile(args: argparse.Namespace) -> int:
    prob = generate_coupled_problem(
        num_nodes=args.nodes,
        num_tasks=args.tasks,
        num_power_states=args.power_states,
        seed=args.seed,
    )
    hubo = VaisheshikaHUBOCompiler().compile(prob)
    ising = hubo_to_ising(hubo)

    topo_map = {
        "heavy_hex": "heavy_hex",
        "grid": "planar_grid",
        "all_to_all": "all_to_all",
    }
    rep = compile_paulihedral_schedule(ising, topology=topo_map[args.topology])
    assert rep.optimized_ir is not None

    if args.target == "openqasm3":
        source = circuit_ir_to_openqasm3(
            rep.optimized_ir,
            header_comment=(
                f"PravahaQ Paulihedral ({args.topology}) | "
                f"CX: {rep.naive_cx_count} -> {rep.post_cancellation_cx_count} "
                f"({rep.cx_reduction_percentage:.1f}% reduction)"
            ),
        )
    else:
        source, qir_profile = circuit_ir_to_cudaq_kernel(rep.optimized_ir)
        source = (
            f"# QIR Resource Profile ({qir_profile.profile_version}): "
            f"qubits={qir_profile.num_qubits_required}, "
            f"instructions={qir_profile.quantum_instruction_count}, "
            f"2Q={qir_profile.two_qubit_entangling_count}, "
            f"base_profile={qir_profile.supports_base_profile}\n"
            + source
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(source, encoding="utf-8")

    print(
        f"[+] PravahaQ compile ({args.target} | {args.topology}) | "
        f"Qubits: {ising.num_qubits} | CX: {rep.naive_cx_count} -> "
        f"{rep.post_cancellation_cx_count} ({rep.cx_reduction_percentage:.1f}% canceled) | "
        f"Routed 2Q: {rep.total_routed_2q_gates}"
    )
    print(source)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "optimize":
        return _run_optimize(args)
    if args.command == "compile":
        return _run_compile(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
