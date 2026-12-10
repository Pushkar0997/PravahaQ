"""
PravahaQ Developer Python SDK Client
====================================
High-level, domain-agnostic interface for solving arbitrary QUBO/3-body HUBO
and Ising Spin-Glass instances (`solve_hubo`, `solve_ising`), Markowitz
Portfolio Optimization (`optimize_portfolio`), and Coupled Edge-AI & Microgrid
Dispatch (`optimize_cluster`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pravaha_q.algorithms.bf_dcqo import BFDCQOEngine
from pravaha_q.algorithms.iqo_branch_and_bound import IQOBranchAndBoundSolver
from pravaha_q.domain.generic_hubo import (
    PortfolioEvaluation,
    build_portfolio_hubo,
    evaluate_portfolio_bitstring,
)
from pravaha_q.domain.problem_generator import generate_coupled_problem
from pravaha_q.encodings.pauli_correlation_encoding import MultistagePCEEncoder
from pravaha_q.math_engine.hubo_builder import HUBOPolynomial, VaisheshikaHUBOCompiler
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass, hubo_to_ising
from pravaha_q.math_engine.validator import SolverStatus
from pravaha_q.solvers.base import ExecutionMode, SolverResult
from pravaha_q.solvers.cirq_adapter import CirqGridSolver
from pravaha_q.solvers.pennylane_adapter import PennyLanePCESolver
from pravaha_q.solvers.qiskit_adapter import QiskitBFDCQOSolver
from pravaha_q.tensor_network.mps_simulator import MPSSimulator

VALID_ALGORITHMS = frozenset({"bf_dcqo", "pce", "iqo_bnb", "mps"})
VALID_SDKS = frozenset({"qiskit", "pennylane", "cirq", "native"})


@dataclass(frozen=True)
class PortfolioOptimizationResult:
    """Structured result returned by `PravahaClient.optimize_portfolio`."""

    solver_result: SolverResult
    portfolio_metrics: PortfolioEvaluation
    ising: IsingSpinGlass
    hubo: HUBOPolynomial


def _min_pce_qubits_for_vars(num_vars: int, max_body_k: int = 3) -> int:
    """Return the smallest physical qubit count n whose k-body PCE capacity >= num_vars."""
    for n in range(3, 24):
        cap = 3 * n
        if max_body_k >= 2 and n >= 2:
            cap += 3 * math.comb(n, 2)
        if max_body_k >= 3 and n >= 3:
            cap += 3 * math.comb(n, 3)
        if cap >= num_vars:
            return n
    return max(4, num_vars)


class PravahaClient:
    """High-level Python SDK client for PravahaQ."""

    def __init__(self, default_sdk: str = "qiskit") -> None:
        normalized = default_sdk.lower().strip()
        if normalized not in VALID_SDKS:
            raise ValueError(
                f"Unsupported default_sdk={default_sdk!r}; choose from {sorted(VALID_SDKS)}."
            )
        self.default_sdk = normalized

    def solve_ising(
        self,
        ising: IsingSpinGlass,
        *,
        algorithm: str = "bf_dcqo",
        sdk: str | None = None,
        num_qubits: int | None = None,
        shots: int = 512,
        seed: int = 42,
    ) -> SolverResult:
        """Solve any canonical IsingSpinGlass with the requested algorithm and SDK."""
        algo = algorithm.lower().strip()
        if algo not in VALID_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm={algorithm!r}; choose from {sorted(VALID_ALGORITHMS)}."
            )
        backend_sdk = (sdk or self.default_sdk).lower().strip()
        if backend_sdk not in VALID_SDKS:
            raise ValueError(
                f"Unsupported sdk={sdk!r}; choose from {sorted(VALID_SDKS)}."
            )

        if algo == "pce":
            n_phys = (
                int(num_qubits)
                if num_qubits is not None
                else _min_pce_qubits_for_vars(ising.num_qubits)
            )
            if backend_sdk == "pennylane":
                return PennyLanePCESolver(num_qubits=n_phys, seed=seed).solve(ising)
            t0 = time.perf_counter()
            pce_res = MultistagePCEEncoder(num_qubits=n_phys, seed=seed).solve(ising)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SolverResult(
                solver_name=f"MultistagePCE-{n_phys}Q",
                sdk_name=backend_sdk,
                num_qubits=n_phys,
                best_bitstring=pce_res.best_bitstring,
                best_energy=round(float(pce_res.best_energy), 6),
                expectation_energy=round(float(pce_res.best_energy), 6),
                approximation_ratio=None,
                execution_time_ms=elapsed_ms,
                bitstring_counts={pce_res.best_bitstring: shots},
                execution_mode=ExecutionMode.IDEAL_STATEVECTOR,
                solver_status=SolverStatus.FEASIBLE_INCUMBENT,
                metadata={
                    "algorithm": "pce",
                    "logical_variables": ising.num_qubits,
                    "physical_qubits": n_phys,
                    "compression_ratio": round(pce_res.compression_ratio, 3),
                },
            )

        if algo == "iqo_bnb":
            t0 = time.perf_counter()
            iqo_res = IQOBranchAndBoundSolver(seed=seed).solve(ising)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SolverResult(
                solver_name="IQO-BranchAndBound",
                sdk_name=backend_sdk,
                num_qubits=ising.num_qubits,
                best_bitstring=iqo_res.best_bitstring,
                best_energy=round(float(iqo_res.best_energy), 6),
                expectation_energy=round(float(iqo_res.best_energy), 6),
                approximation_ratio=None,
                execution_time_ms=elapsed_ms,
                bitstring_counts={iqo_res.best_bitstring: shots},
                execution_mode=ExecutionMode.IDEAL_STATEVECTOR,
                solver_status=SolverStatus.FEASIBLE_INCUMBENT,
                metadata={
                    "algorithm": "iqo_bnb",
                    "branches_explored": iqo_res.branches_explored,
                    "reduction_steps": len(iqo_res.reduction_trace),
                },
            )

        if algo == "mps":
            t0 = time.perf_counter()
            mps_res = MPSSimulator(shots=shots, seed=seed).solve(ising)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SolverResult(
                solver_name="MPS-TensorNetwork",
                sdk_name="native_mps",
                num_qubits=ising.num_qubits,
                best_bitstring=mps_res.best_bitstring,
                best_energy=round(float(mps_res.best_energy), 6),
                expectation_energy=round(float(mps_res.expectation_energy), 6),
                approximation_ratio=None,
                execution_time_ms=elapsed_ms,
                bitstring_counts=dict(mps_res.bitstring_counts),
                execution_mode=ExecutionMode.SHOT_SIMULATION,
                solver_status=SolverStatus.FEASIBLE_INCUMBENT,
                metadata={
                    "algorithm": "mps",
                    "max_bond_dim": mps_res.achieved_max_bond,
                    "truncation_error": round(mps_res.truncation_error, 8),
                },
            )

        # Default: bf_dcqo
        if backend_sdk == "qiskit":
            return QiskitBFDCQOSolver(shots=shots, seed=seed).solve(ising)
        if backend_sdk == "cirq":
            return CirqGridSolver(shots=shots, seed=seed).solve(ising)

        # native (or pennylane fallback for direct BF-DCQO)
        t0 = time.perf_counter()
        bf_res = BFDCQOEngine(shots=shots, seed=seed).run(ising)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SolverResult(
            solver_name="BF-DCQO-Native",
            sdk_name=backend_sdk,
            num_qubits=ising.num_qubits,
            best_bitstring=bf_res.best_bitstring,
            best_energy=round(float(bf_res.best_energy), 6),
            expectation_energy=round(float(bf_res.final_expectation_energy), 6),
            approximation_ratio=None,
            execution_time_ms=elapsed_ms,
            bitstring_counts=dict(bf_res.bitstring_counts),
            execution_mode=ExecutionMode.SHOT_SIMULATION,
            solver_status=SolverStatus.FEASIBLE_INCUMBENT,
            metadata={
                "algorithm": "bf_dcqo",
                "iterations": len(bf_res.iteration_history),
            },
        )

    def solve_hubo(
        self,
        hubo: HUBOPolynomial,
        *,
        algorithm: str = "bf_dcqo",
        sdk: str | None = None,
        num_qubits: int | None = None,
        shots: int = 512,
        seed: int = 42,
    ) -> SolverResult:
        """Compile any `HUBOPolynomial` to `IsingSpinGlass` and solve it."""
        ising = hubo_to_ising(hubo)
        return self.solve_ising(
            ising,
            algorithm=algorithm,
            sdk=sdk,
            num_qubits=num_qubits,
            shots=shots,
            seed=seed,
        )

    def optimize_portfolio(
        self,
        expected_returns: Sequence[float] | np.ndarray,
        covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
        budget_k: int,
        *,
        algorithm: str = "bf_dcqo",
        sdk: str | None = None,
        num_qubits: int | None = None,
        risk_aversion: float = 0.5,
        penalty_lambda1: float = 2.0,
        penalty_lambda2: float = 4.0,
        cubic_sector_triads: dict[tuple[int, int, int], float] | None = None,
        shots: int = 512,
        seed: int = 42,
    ) -> PortfolioOptimizationResult:
        """Solve a Markowitz Portfolio Optimization HUBO with slack-free budget cap."""
        inst = build_portfolio_hubo(
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            budget_k=budget_k,
            risk_aversion=risk_aversion,
            penalty_lambda1=penalty_lambda1,
            penalty_lambda2=penalty_lambda2,
            cubic_sector_triads=cubic_sector_triads,
        )
        ising = hubo_to_ising(inst.hubo)
        solver_res = self.solve_ising(
            ising,
            algorithm=algorithm,
            sdk=sdk,
            num_qubits=num_qubits,
            shots=shots,
            seed=seed,
        )
        metrics = evaluate_portfolio_bitstring(
            bitstring=solver_res.best_bitstring,
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            budget_k=budget_k,
            risk_aversion=risk_aversion,
            cubic_sector_triads=cubic_sector_triads,
        )
        return PortfolioOptimizationResult(
            solver_result=solver_res,
            portfolio_metrics=metrics,
            ising=ising,
            hubo=inst.hubo,
        )

    def optimize_cluster(
        self,
        num_nodes: int = 3,
        num_tasks: int = 4,
        *,
        num_power_states: int = 1,
        algorithm: str = "bf_dcqo",
        sdk: str | None = None,
        num_qubits: int | None = None,
        shots: int = 512,
        seed: int = 42,
    ) -> SolverResult:
        """Optimize a Coupled Edge-AI & Microgrid Dispatch instance (backward-compatible)."""
        prob = generate_coupled_problem(
            num_nodes=num_nodes,
            num_tasks=num_tasks,
            num_power_states=num_power_states,
            seed=seed,
        )
        hubo = VaisheshikaHUBOCompiler().compile(prob)
        return self.solve_hubo(
            hubo,
            algorithm=algorithm,
            sdk=sdk,
            num_qubits=num_qubits,
            shots=shots,
            seed=seed,
        )
