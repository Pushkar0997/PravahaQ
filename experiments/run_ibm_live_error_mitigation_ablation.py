"""
PravahaQ / PramitiQ — Live Silicon Error Mitigation Ablation on IBM Heron r2
============================================================================
Replaces simulated-only ZNE studies with real live IBM Heron r2 (`ibm_kingston`)
hardware error-mitigation telemetry on real S&P-500 portfolio Hamiltonians:

  Part A — 20Q Exact Ground-Truth EstimatorV2 Mitigation Ladder
    Real 20-asset S&P-500 heavy-hex BF-DCQO circuit (0 SWAPs).
    Exact noiseless reference <H_Ising>_ideal is computed via Statevector
    (2^20 amplitudes, exact to 1e-14), then compared against 4 live hardware arms:
      1. raw               : resilience_level=0, DD off, twirling off
      2. dd_twirl          : resilience_level=0, XY4 DD + gate/measure twirling
      3. trex_dd_twirl     : resilience_level=1 (TREX + XY4 DD + twirling)
      4. zne_trex_dd_twirl : resilience_level=2 (TREX + ZNE [1,3,5] + XY4 DD + twirling)

  Part B — 50Q Utility-Scale SamplerV2 Mitigation Ablation (K=18)
    Real 50-asset S&P-500 heavy-hex BF-DCQO circuit (0 SWAPs, 4,096 shots/arm):
      1. raw      : DD off, twirling off
      2. dd_only  : XY4 Dynamical Decoupling only
      3. dd_twirl : XY4 DD + Pauli gate twirling + measure twirling
    Evaluates raw exact-K feasibility, raw penalized CVaR-10%, mean repair flips,
    and full-covariance repaired S&P-500 portfolio objective.

Safety Protocol:
  - Defaults to `--dry-run` (0 QPU shots consumed).
  - Live submission requires BOTH `--submit` AND `--confirm-live-qpu`.
  - Aborts live submission if `transpiled_depth > 120`.
  - Auto-redacts API tokens and CRNs from all outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR), str(ROOT_DIR / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.run_ibm_frontier_cvar_qaoa_156q import (  # noqa: E402
    DEFAULT_MARKET_JSON,
    MAX_LIVE_DEPTH,
    _load_dotenv_if_available,
    _vectorized_full_cov_eval,
    slice_real_market_universe,
)
from pravaha_q.domain.utility_portfolio_100q import (  # noqa: E402
    MarketUniverse100,
    embed_portfolio_onto_heavy_hex,
    load_market_universe_from_json,
    repair_cardinality_deterministic,
)
from pravaha_q.solvers.ibm_runtime_hardware import (  # noqa: E402
    _extract_median_2q_error,
    _extract_sampler_counts,
    _normalize_bitstring,
)
from pravaha_q.solvers.utility_100q_bfdcqo import (  # noqa: E402
    build_hardware_native_100q_bfdcqo_circuit,
    redact_sensitive_text,
)

SCHEMA_VERSION = "pravahaq.live_silicon_mitigation_ablation.v1"


def build_ising_sparse_pauli_op(
    num_qubits: int,
    h: dict[int, float],
    J: dict[tuple[int, int], float],
    K: dict[tuple[int, int, int], float],
) -> Any:
    """
    Build a Qiskit `SparsePauliOp` for:
        H = sum_i h_i Z_i + sum_{i<j} J_{ij} Z_i Z_j + sum_{i<j<k} K_{ijk} Z_i Z_j Z_k
    respecting Qiskit's little-endian Pauli string convention (qubit q sits at
    string index `num_qubits - 1 - q`).
    """
    from qiskit.quantum_info import SparsePauliOp

    terms: list[tuple[str, float]] = []
    n = int(num_qubits)

    def _label(qubits: tuple[int, ...]) -> str:
        chars = ["I"] * n
        for q in qubits:
            chars[n - 1 - int(q)] = "Z"
        return "".join(chars)

    for i, coeff in sorted(h.items()):
        if abs(float(coeff)) > 1e-12:
            terms.append((_label((i,)), float(coeff)))
    for (i, j), coeff in sorted(J.items()):
        if abs(float(coeff)) > 1e-12:
            terms.append((_label((i, j)), float(coeff)))
    for (i, j, k), coeff in sorted(K.items()):
        if abs(float(coeff)) > 1e-12:
            terms.append((_label((i, j, k)), float(coeff)))

    return SparsePauliOp.from_list(terms).simplify()


def compute_exact_statevector_expectation(
    logical_circuit: Any,
    logical_observable: Any,
) -> float:
    """Compute exact noiseless <psi| H_Ising |psi> for N <= 22 via Qiskit Statevector."""
    from qiskit.quantum_info import Statevector

    qc_no_meas = logical_circuit.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(qc_no_meas)
    return float(np.real(sv.expectation_value(logical_observable)))


def evaluate_sampler_counts_on_market(
    counts: dict[str, int],
    market: MarketUniverse100,
    penalty_lambda: float = 0.25,
) -> dict[str, Any]:
    """Evaluate SamplerV2 bitstring distribution against full-covariance S&P-500 objective."""
    n = len(market.tickers)
    k_target = int(market.budget_k)

    norm_counts: dict[str, int] = {}
    for raw_bs, cnt in counts.items():
        c = int(cnt)
        if c <= 0:
            continue
        bs = _normalize_bitstring(str(raw_bs), n, reverse_endian=True)
        norm_counts[bs] = norm_counts.get(bs, 0) + c

    bitstrings = list(norm_counts.keys())
    counts_arr = np.array([norm_counts[b] for b in bitstrings], dtype=np.int64)
    total_shots = max(1, int(np.sum(counts_arr)))

    _raw_obj, raw_pen, cards = _vectorized_full_cov_eval(
        bitstrings, market, card_penalty_lambda=penalty_lambda
    )
    exact_shots = int(np.sum(counts_arr[cards == float(k_target)]))

    # Raw CVaR-10%
    order = np.argsort(raw_pen)
    cvar_budget = max(1, int(round(0.10 * total_shots)))
    taken = 0
    cvar_acc = 0.0
    for idx in order:
        c = int(counts_arr[idx])
        use = min(c, cvar_budget - taken)
        cvar_acc += float(raw_pen[idx]) * use
        taken += use
        if taken >= cvar_budget:
            break

    repaired_best = float("inf")
    repaired_weighted_sum = 0.0
    hamming_weighted_sum = 0.0
    best_rep: dict[str, Any] = {}
    for idx, bs in enumerate(bitstrings):
        c = int(counts_arr[idx])
        rep = repair_cardinality_deterministic(bs, market, polish_swaps=0)
        rep_obj = float(rep["objective_value"])
        hamming = float(rep["hamming_distance"])
        repaired_weighted_sum += rep_obj * c
        hamming_weighted_sum += hamming * c
        if rep_obj < repaired_best:
            repaired_best = rep_obj
            best_rep = rep

    return {
        "total_shots": total_shots,
        "unique_bitstrings": len(bitstrings),
        "raw_feasible_rate_pct": round(100.0 * exact_shots / total_shots, 4),
        "raw_cvar_10pct_penalized": round(cvar_acc / max(taken, 1), 6),
        "repaired_best_objective": round(repaired_best, 6),
        "repaired_mean_objective": round(repaired_weighted_sum / total_shots, 6),
        "mean_repair_hamming_flips": round(hamming_weighted_sum / total_shots, 4),
        "best_portfolio_annual_return": round(float(best_rep.get("expected_return", 0.0)), 6),
        "best_portfolio_annual_vol": round(float(best_rep.get("portfolio_vol", 0.0)), 6),
        "best_portfolio_sharpe": round(float(best_rep.get("sharpe_proxy", 0.0)), 4),
    }


def _configure_estimator_arm(options: Any, arm_name: str, shots: int) -> None:
    """Configure IBM Runtime EstimatorV2 options for each ablation arm."""
    options.default_shots = int(shots)
    if arm_name == "raw":
        options.resilience_level = 0
        options.dynamical_decoupling.enable = False
        options.twirling.enable_gates = False
        options.twirling.enable_measure = False
    elif arm_name == "dd_twirl":
        options.resilience_level = 0
        options.dynamical_decoupling.enable = True
        options.dynamical_decoupling.sequence_type = "XY4"
        options.twirling.enable_gates = True
        options.twirling.enable_measure = True
    elif arm_name == "trex_dd_twirl":
        options.resilience_level = 1
        options.dynamical_decoupling.enable = True
        options.dynamical_decoupling.sequence_type = "XY4"
        options.twirling.enable_gates = True
        options.twirling.enable_measure = True
    elif arm_name == "zne_trex_dd_twirl":
        options.resilience_level = 2
        options.resilience.zne.noise_factors = (1, 3, 5)
        options.resilience.zne.extrapolator = ("exponential", "linear")
        options.dynamical_decoupling.enable = True
        options.dynamical_decoupling.sequence_type = "XY4"
        options.twirling.enable_gates = True
        options.twirling.enable_measure = True
    else:
        raise ValueError(f"Unknown Estimator arm: {arm_name!r}")


def _configure_sampler_arm(options: Any, arm_name: str, shots: int) -> None:
    """Configure IBM Runtime SamplerV2 options for each 50Q ablation arm."""
    options.default_shots = int(shots)
    if arm_name == "raw":
        options.dynamical_decoupling.enable = False
        options.twirling.enable_gates = False
        options.twirling.enable_measure = False
    elif arm_name == "dd_only":
        options.dynamical_decoupling.enable = True
        options.dynamical_decoupling.sequence_type = "XY4"
        options.twirling.enable_gates = False
        options.twirling.enable_measure = False
    elif arm_name == "dd_twirl":
        options.dynamical_decoupling.enable = True
        options.dynamical_decoupling.sequence_type = "XY4"
        options.twirling.enable_gates = True
        options.twirling.enable_measure = True
    else:
        raise ValueError(f"Unknown Sampler arm: {arm_name!r}")


def _transpile_onto_physical_layout(
    qc: Any,
    backend: Any,
    physical_layout: list[int],
) -> tuple[Any, dict[str, Any]]:
    from qiskit import transpile

    if max(physical_layout) < int(backend.num_qubits):
        isa_qc = transpile(
            qc,
            backend=backend,
            initial_layout=physical_layout,
            optimization_level=3,
            seed_transpiler=42,
        )
    else:
        isa_qc = transpile(
            qc,
            backend=backend,
            optimization_level=3,
            seed_transpiler=42,
        )
    ops = {str(k): int(v) for k, v in isa_qc.count_ops().items()}
    two_q = sum(v for k, v in ops.items() if k in {"cz", "ecr", "cx", "rzz"})
    stats = {
        "depth": int(isa_qc.depth()),
        "two_qubit_gate_count": int(two_q),
        "swap_count": int(ops.get("swap", 0)),
        "ops": ops,
    }
    return isa_qc, stats


def _extract_coupling_edges(backend: Any) -> list[tuple[int, int]]:
    cmap = getattr(backend, "coupling_map", None)
    if cmap is None:
        return []
    edges: set[tuple[int, int]] = set()
    for u, v in cmap.get_edges():
        a, b = int(u), int(v)
        if a != b:
            edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def _offline_heavy_hex_edges(num_qubits: int) -> list[tuple[int, int]]:
    """Deterministic degree-<=3 heavy-hex-like graph for offline dry-run verification."""
    edges: list[tuple[int, int]] = [(i, i + 1) for i in range(num_qubits - 1)]
    for i in range(0, num_qubits - 4, 4):
        edges.append((i, i + 4))
    return sorted(set(edges))


def run_ablation(
    *,
    market_json: Path,
    backend_name: str,
    shots_20q: int,
    shots_50q: int,
    submit: bool,
    confirm_live_qpu: bool,
    output_dir: Path,
) -> dict[str, Any]:
    _load_dotenv_if_available()
    t_start = time.perf_counter()

    full_market = load_market_universe_from_json(market_json)
    market_20 = slice_real_market_universe(full_market, num_assets=20, budget_k=7)
    market_50 = slice_real_market_universe(full_market, num_assets=50, budget_k=18)

    live_mode = bool(submit and confirm_live_qpu)
    if submit and not confirm_live_qpu:
        raise ValueError(
            "Safety lock: --submit requires --confirm-live-qpu to prevent accidental QPU spend."
        )

    backend = None
    backend_resolved = "offline_synthetic_heron"
    median_2q_err = 0.0025
    coupling_edges: list[tuple[int, int]] = []

    token = os.getenv("IBM_QUANTUM_TOKEN", "").strip()
    instance = os.getenv("IBM_QUANTUM_INSTANCE", "").strip() or None
    try:
        if not token:
            raise RuntimeError("IBM_QUANTUM_TOKEN not set.")
        from qiskit_ibm_runtime import QiskitRuntimeService

        svc = QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=token,
            instance=instance,
        )
        if backend_name in ("least_busy", "auto", ""):
            backend = svc.least_busy(operational=True, simulator=False, min_num_qubits=50)
        else:
            backend = svc.backend(backend_name)
        backend_resolved = str(getattr(backend, "name", backend_name))
        median_2q_err = float(_extract_median_2q_error(backend) or 0.0025)
        coupling_edges = _extract_coupling_edges(backend)
    except Exception as exc:
        if live_mode:
            raise RuntimeError(
                f"Cannot connect to live IBM backend: {redact_sensitive_text(str(exc))}"
            ) from exc
        from qiskit.providers.fake_provider import GenericBackendV2

        coupling_edges = _offline_heavy_hex_edges(60)
        backend = GenericBackendV2(
            num_qubits=60,
            basis_gates=["cz", "id", "rz", "sx", "x"],
            coupling_map=coupling_edges + [(v, u) for u, v in coupling_edges],
            seed=42,
        )

    # ------------------------------------------------------------------
    # Part A: 20Q Exact-Reference EstimatorV2 Mitigation Ladder
    # ------------------------------------------------------------------
    emb_20 = embed_portfolio_onto_heavy_hex(market_20, coupling_edges=coupling_edges)
    h_20 = {int(k): float(v) for k, v in emb_20["ising_h"].items()}
    j_20 = {(int(u), int(v)): float(val) for (u, v), val in emb_20["ising_J"].items()}
    k_20 = {(int(a), int(b), int(c)): float(val) for (a, b, c), val in emb_20["ising_K"].items()}
    layout_20 = [int(q) for q in emb_20["physical_layout"]]

    qc_20_with_meas = build_hardware_native_100q_bfdcqo_circuit(
        num_qubits=20,
        h=h_20,
        J=j_20,
        K=k_20,
        bias_fields={i: 0.15 * float(h_20.get(i, 0.0)) for i in range(20)},
        steps=2,
        dt=0.25,
        alpha_scale=1.0,
    )
    qc_20_logical = qc_20_with_meas.remove_final_measurements(inplace=False)

    obs_20_logical = build_ising_sparse_pauli_op(20, h_20, j_20, k_20)
    t_sv = time.perf_counter()
    exact_ideal_energy_20q = compute_exact_statevector_expectation(
        qc_20_logical, obs_20_logical
    )
    sv_elapsed = time.perf_counter() - t_sv

    isa_qc_20, isa_stats_20 = _transpile_onto_physical_layout(
        qc_20_logical, backend, layout_20
    )
    isa_obs_20 = obs_20_logical.apply_layout(isa_qc_20.layout)

    # ------------------------------------------------------------------
    # Part B: 50Q Utility-Scale SamplerV2 Mitigation Ablation
    # ------------------------------------------------------------------
    emb_50 = embed_portfolio_onto_heavy_hex(market_50, coupling_edges=coupling_edges)
    h_50 = {int(k): float(v) for k, v in emb_50["ising_h"].items()}
    j_50 = {(int(u), int(v)): float(val) for (u, v), val in emb_50["ising_J"].items()}
    k_50 = {(int(a), int(b), int(c)): float(val) for (a, b, c), val in emb_50["ising_K"].items()}
    layout_50 = [int(q) for q in emb_50["physical_layout"]]

    qc_50_logical = build_hardware_native_100q_bfdcqo_circuit(
        num_qubits=50,
        h=h_50,
        J=j_50,
        K=k_50,
        bias_fields={i: 0.20 * float(np.sign(h_50.get(i, 0.0))) for i in range(50)},
        steps=1,
        dt=0.25,
        alpha_scale=1.0,
    )
    isa_qc_50, isa_stats_50 = _transpile_onto_physical_layout(
        qc_50_logical, backend, layout_50
    )

    if live_mode and (
        isa_stats_20["depth"] > MAX_LIVE_DEPTH or isa_stats_50["depth"] > MAX_LIVE_DEPTH
    ):
        raise RuntimeError(
            f"Safety depth gate tripped (cap={MAX_LIVE_DEPTH}): "
            f"20Q depth={isa_stats_20['depth']}, 50Q depth={isa_stats_50['depth']}."
        )

    estimator_arms = ["raw", "dd_twirl", "trex_dd_twirl", "zne_trex_dd_twirl"]
    sampler_arms = ["raw", "dd_only", "dd_twirl"]

    part_a_results: list[dict[str, Any]] = []
    part_b_results: list[dict[str, Any]] = []

    if live_mode:
        from qiskit_ibm_runtime import EstimatorV2, SamplerV2

        print(
            f"[LIVE] Starting Part A (20Q EstimatorV2, 4 arms) on {backend_resolved} "
            f"(depth={isa_stats_20['depth']}, cz={isa_stats_20['two_qubit_gate_count']}, "
            f"ideal <H>={exact_ideal_energy_20q:.6f})..."
        )
        raw_abs_err: float | None = None
        for arm in estimator_arms:
            estimator = EstimatorV2(mode=backend)
            _configure_estimator_arm(estimator.options, arm, shots_20q)
            t0 = time.perf_counter()
            job = estimator.run([(isa_qc_20, isa_obs_20)])
            job_id = str(job.job_id())
            print(f"  [Part A | {arm}] submitted job_id={job_id} — waiting...")
            pub_res = job.result()[0]
            evs = float(np.asarray(pub_res.data.evs).reshape(-1)[0])
            stds = float(np.asarray(pub_res.data.stds).reshape(-1)[0])
            abs_err = abs(evs - exact_ideal_energy_20q)
            if arm == "raw":
                raw_abs_err = abs_err
            rel_reduction_pct = (
                round(100.0 * (raw_abs_err - abs_err) / max(raw_abs_err, 1e-12), 2)
                if raw_abs_err is not None
                else 0.0
            )
            elapsed = round(time.perf_counter() - t0, 2)
            record = {
                "arm": arm,
                "job_id": job_id,
                "shots": int(shots_20q),
                "measured_expectation": round(evs, 6),
                "std_error": round(stds, 6),
                "ideal_expectation": round(exact_ideal_energy_20q, 6),
                "abs_error_vs_ideal": round(abs_err, 6),
                "error_reduction_vs_raw_pct": rel_reduction_pct,
                "wall_time_s": elapsed,
            }
            part_a_results.append(record)
            print(
                f"  [Part A | {arm}] <H>={evs:.5f} +/- {stds:.5f} | "
                f"|err|={abs_err:.5f} ({rel_reduction_pct:+.2f}% vs raw) in {elapsed}s"
            )

        print(
            f"[LIVE] Starting Part B (50Q SamplerV2, 3 arms) on {backend_resolved} "
            f"(depth={isa_stats_50['depth']}, cz={isa_stats_50['two_qubit_gate_count']})..."
        )
        for arm in sampler_arms:
            sampler = SamplerV2(mode=backend)
            _configure_sampler_arm(sampler.options, arm, shots_50q)
            t0 = time.perf_counter()
            job = sampler.run([isa_qc_50], shots=int(shots_50q))
            job_id = str(job.job_id())
            print(f"  [Part B | {arm}] submitted job_id={job_id} — waiting...")
            pub_res = job.result()[0]
            counts = _extract_sampler_counts(pub_res)
            metrics = evaluate_sampler_counts_on_market(counts, market_50)
            elapsed = round(time.perf_counter() - t0, 2)
            record = {
                "arm": arm,
                "job_id": job_id,
                "wall_time_s": elapsed,
                **metrics,
            }
            part_b_results.append(record)
            print(
                f"  [Part B | {arm}] exact-K={metrics['raw_feasible_rate_pct']:.2f}% | "
                f"CVaR-10%={metrics['raw_cvar_10pct_penalized']:.4f} | "
                f"repaired_best={metrics['repaired_best_objective']:.4f} in {elapsed}s"
            )
    else:
        for arm in estimator_arms:
            part_a_results.append(
                {
                    "arm": arm,
                    "job_id": f"DRY_RUN_20Q_{arm.upper()}",
                    "shots": 0,
                    "ideal_expectation": round(exact_ideal_energy_20q, 6),
                    "status": "dry_run_validated",
                }
            )
        for arm in sampler_arms:
            part_b_results.append(
                {
                    "arm": arm,
                    "job_id": f"DRY_RUN_50Q_{arm.upper()}",
                    "shots": 0,
                    "status": "dry_run_validated",
                }
            )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "execution_mode": "HARDWARE" if live_mode else "DRY_RUN",
        "is_fallback": not live_mode,
        "backend": {
            "name": backend_resolved,
            "num_qubits": int(getattr(backend, "num_qubits", 0)),
            "median_2q_error": round(median_2q_err, 6),
        },
        "market_source": str(market_json.relative_to(ROOT_DIR)).replace("\\", "/"),
        "part_a_20q_estimator_ladder": {
            "num_qubits": 20,
            "budget_k": 7,
            "num_ising_terms": len(obs_20_logical),
            "num_edges": len(j_20),
            "num_triads": len(k_20),
            "physical_layout": layout_20,
            "exact_statevector_ideal_energy": round(exact_ideal_energy_20q, 8),
            "statevector_compute_s": round(sv_elapsed, 3),
            "transpiled": isa_stats_20,
            "arms": part_a_results,
        },
        "part_b_50q_sampler_ablation": {
            "num_qubits": 50,
            "budget_k": 18,
            "num_edges": len(j_50),
            "num_triads": len(k_50),
            "physical_layout": layout_50,
            "transpiled": isa_stats_50,
            "arms": part_b_results,
        },
        "total_wall_time_s": round(time.perf_counter() - t_start, 2),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    mode_tag = "hardware" if live_mode else "dry_run"
    out_path = output_dir / f"live_mitigation_ablation_{backend_resolved}_{mode_tag}_{ts_tag}.json"
    safe_json = redact_sensitive_text(json.dumps(payload, indent=2))
    out_path.write_text(safe_json, encoding="utf-8")
    payload["artifact_path"] = str(out_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live IBM Heron r2 Error Mitigation Ablation (20Q EstimatorV2 + 50Q SamplerV2)."
    )
    parser.add_argument("--market-json", type=Path, default=DEFAULT_MARKET_JSON)
    parser.add_argument("--backend", type=str, default="least_busy")
    parser.add_argument("--shots-20q", type=int, default=4096)
    parser.add_argument("--shots-50q", type=int, default=4096)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--confirm-live-qpu", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "experiments" / "results" / "qpu_runs",
    )
    args = parser.parse_args()

    res = run_ablation(
        market_json=args.market_json,
        backend_name=args.backend,
        shots_20q=args.shots_20q,
        shots_50q=args.shots_50q,
        submit=args.submit,
        confirm_live_qpu=args.confirm_live_qpu,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "execution_mode": res["execution_mode"],
                "backend": res["backend"],
                "20q_depth": res["part_a_20q_estimator_ladder"]["transpiled"]["depth"],
                "20q_cz": res["part_a_20q_estimator_ladder"]["transpiled"]["two_qubit_gate_count"],
                "20q_swaps": res["part_a_20q_estimator_ladder"]["transpiled"]["swap_count"],
                "20q_ideal_energy": res["part_a_20q_estimator_ladder"][
                    "exact_statevector_ideal_energy"
                ],
                "50q_depth": res["part_b_50q_sampler_ablation"]["transpiled"]["depth"],
                "50q_cz": res["part_b_50q_sampler_ablation"]["transpiled"]["two_qubit_gate_count"],
                "50q_swaps": res["part_b_50q_sampler_ablation"]["transpiled"]["swap_count"],
                "artifact_path": res["artifact_path"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
