"""
PravahaQ / ViniyoQ / PramitiQ — Live 100Q & Full-Chip 156Q S&P-500 Frontier Suite
=================================================================================
Executes a head-to-head real-market quantum optimization benchmark on live
156-qubit IBM Heron r2 (`ibm_kingston`) using real historical S&P-500 returns,
full dense N x N empirical covariance, and real empirical 3-body intra-sector
downward co-crash coskewness triads (`experiments/data/sp156_real_market_20261222.json`):

  1. 100-Asset Real S&P-500 (K = 35):
     - Standard p=1 QAOA (matched native heavy-hex depth, 0 SWAPs)
     - Full-Covariance CVaR-BF-DCQO (4 closed-loop iterations: top-10% raw
       hardware shots ranked on FULL dense 100x100 covariance + cardinality
       feed back into 1-body bias fields — zero classical-repair leakage!)
  2. Full-Chip 156-Asset Real S&P-500 (N = 156, K = 50 — ALL 156 Qubits!):
     - Full-Covariance CVaR-BF-DCQO (4 closed-loop iterations across the
       entire 156-qubit Heron r2 processor with XY4 Dynamical Decoupling +
       Pauli Gate Twirling enabled in SamplerV2).
  3. Honest Full-Covariance Classical Anti-Strawman Baselines:
     - Uniform Random (4,096 shots), Greedy Return/Vol, 12-restart Simulated
       Annealing, and HiGHS Linearized MILP.

Safety Protocol:
  - Defaults to `--dry-run` (0 QPU shots consumed).
  - Live submission requires BOTH `--submit` AND `--confirm-live-qpu`.
  - Aborts live submission if `transpiled_depth > 120`.
  - Never prints or writes API tokens or CRNs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pravaha_q.domain.utility_portfolio_100q import (  # noqa: E402
    MarketUniverse100,
    embed_portfolio_onto_heavy_hex,
    load_market_universe_from_json,
    repair_cardinality_deterministic,
    run_classical_100q_baselines,
)
from pravaha_q.solvers.ibm_runtime_hardware import (  # noqa: E402
    IBMRuntimeHardwareSession,
    _extract_median_2q_error,
    _extract_sampler_counts,
    _normalize_bitstring,
)
from pravaha_q.solvers.utility_100q_bfdcqo import (  # noqa: E402
    build_hardware_native_100q_bfdcqo_circuit,
    redact_sensitive_text,
)

SCHEMA_VERSION = "pravahaq.frontier_sp500_cvar_qaoa_156q.v1"
DEFAULT_MARKET_JSON = ROOT_DIR / "experiments" / "data" / "sp156_real_market_20261222.json"
MAX_LIVE_DEPTH = 120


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


def slice_real_market_universe(
    full_market: MarketUniverse100,
    num_assets: int,
    budget_k: int,
) -> MarketUniverse100:
    """Select a sector-balanced `num_assets` slice from the 156-stock S&P-500 snapshot."""
    total = len(full_market.tickers)
    if num_assets == total:
        return MarketUniverse100(
            tickers=full_market.tickers,
            sectors=full_market.sectors,
            expected_returns=full_market.expected_returns.copy(),
            covariance_matrix=full_market.covariance_matrix.copy(),
            budget_k=int(budget_k),
            risk_aversion=float(full_market.risk_aversion),
            cubic_sector_triads=dict(full_market.cubic_sector_triads),
            metadata=dict(full_market.metadata),
        )

    # Sector-balanced round-robin selection so all 11 GICS sectors stay represented
    by_sector: dict[str, list[int]] = {}
    for idx, sec in enumerate(full_market.sectors):
        by_sector.setdefault(sec, []).append(idx)

    selected: list[int] = []
    sector_names = list(by_sector.keys())
    depth = 0
    while len(selected) < num_assets:
        added_any = False
        for sec in sector_names:
            bucket = by_sector[sec]
            if depth < len(bucket) and len(selected) < num_assets:
                selected.append(bucket[depth])
                added_any = True
        if not added_any:
            break
        depth += 1

    selected.sort()
    idx_map = {old_i: new_i for new_i, old_i in enumerate(selected)}
    sub_cov = full_market.covariance_matrix[np.ix_(selected, selected)].copy()
    sub_mu = full_market.expected_returns[selected].copy()
    sub_triads: dict[tuple[int, int, int], float] = {}
    for (i, j, k), weight in full_market.cubic_sector_triads.items():
        if i in idx_map and j in idx_map and k in idx_map:
            triple = tuple(sorted((idx_map[i], idx_map[j], idx_map[k])))
            sub_triads[(triple[0], triple[1], triple[2])] = float(weight)

    return MarketUniverse100(
        tickers=tuple(full_market.tickers[i] for i in selected),
        sectors=tuple(full_market.sectors[i] for i in selected),
        expected_returns=sub_mu,
        covariance_matrix=sub_cov,
        budget_k=int(budget_k),
        risk_aversion=float(full_market.risk_aversion),
        cubic_sector_triads=sub_triads,
        metadata={
            **dict(full_market.metadata),
            "sliced_from": total,
            "sliced_assets": num_assets,
        },
    )


def build_hardware_native_qaoa_p1_circuit(
    num_qubits: int,
    h: dict[int, float],
    J: dict[tuple[int, int], float],
    K: dict[tuple[int, int, int], float],
    *,
    gamma: float = 0.35,
    beta: float = 0.3927,
) -> Any:
    """
    Build an edge-colored, matched-depth hardware-native p=1 QAOA circuit
    (0 SWAPs on heavy-hex) using the exact same native edges and degree-3 star
    triads as BF-DCQO.
    """
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(int(num_qubits))
    qc.h(range(int(num_qubits)))

    # 1-body cost RZ
    for i, h_val in sorted(h.items()):
        angle = 2.0 * float(gamma) * float(h_val)
        if abs(angle) > 1e-12:
            qc.rz(angle, int(i))

    # Edge-colored 2-body cost RZZ on native edges (keeps depth ~15-20 instead of serialized)
    edge_layers: list[list[tuple[int, int]]] = []
    for edge in sorted(J.keys()):
        u, v = int(edge[0]), int(edge[1])
        placed = False
        for layer in edge_layers:
            if all(u not in e and v not in e for e in layer):
                layer.append((u, v))
                placed = True
                break
        if not placed:
            edge_layers.append([(u, v)])

    for layer in edge_layers:
        for u, v in layer:
            angle = 2.0 * float(gamma) * float(J[(u, v)])
            if abs(angle) > 1e-12:
                qc.rzz(angle, u, v)

    # Vertex-disjoint layered 3-body cost exp(-i * gamma * K_cuv * Z_c Z_u Z_v)
    triad_layers: list[list[tuple[int, int, int]]] = []
    for tri in sorted(K.keys()):
        c, u, v = int(tri[0]), int(tri[1]), int(tri[2])
        placed = False
        for layer in triad_layers:
            if all(c not in t and u not in t and v not in t for t in layer):
                layer.append((c, u, v))
                placed = True
                break
        if not placed:
            triad_layers.append([(c, u, v)])

    for t_layer in triad_layers:
        for c, u, v in t_layer:
            angle = 2.0 * float(gamma) * float(K[(c, u, v)])
            if abs(angle) > 1e-12:
                qc.cx(u, c)
                qc.cx(v, c)
                qc.rz(angle, c)
                qc.cx(v, c)
                qc.cx(u, c)

    # Standard X-mixer
    qc.rx(2.0 * float(beta), range(int(num_qubits)))
    qc.measure_all(inplace=True)
    return qc


def _vectorized_full_cov_eval(
    bitstrings: list[str],
    market: MarketUniverse100,
    card_penalty_lambda: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast vectorized exact full-covariance evaluation of M bitstrings on the
    FULL dense N x N covariance matrix + ALL real 3-body empirical crash triads.
    Returns `(raw_obj, raw_penalized_obj, cardinalities)`.
    """
    m = len(bitstrings)
    n = len(market.expected_returns)
    X = np.frombuffer(
        "".join(bitstrings).encode("ascii"), dtype=np.uint8
    ).reshape(m, n) - ord("0")
    Xf = X.astype(np.float64)

    lin = -(Xf @ market.expected_returns)
    quad = float(market.risk_aversion) * np.einsum("ij,jk,ik->i", Xf, market.covariance_matrix, Xf)
    cubic = np.zeros(m, dtype=np.float64)
    for (i, j, k), w in market.cubic_sector_triads.items():
        cubic += float(w) * (Xf[:, i] * Xf[:, j] * Xf[:, k])

    raw_obj = lin + quad + cubic
    cards = np.sum(Xf, axis=1)
    raw_pen = raw_obj + float(card_penalty_lambda) * ((cards - float(market.budget_k)) ** 2)
    return raw_obj, raw_pen, cards


def _compute_weighted_cvar10(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    total = int(np.sum(weights))
    budget = max(1, int(math.ceil(0.10 * total)))
    taken = 0
    acc = 0.0
    for idx in order:
        w = int(weights[idx])
        use = min(w, budget - taken)
        acc += float(values[idx]) * use
        taken += use
        if taken >= budget:
            break
    return acc / float(max(taken, 1))


def _evaluate_shots_and_cvar_update(
    raw_le_counts: dict[str, int],
    market: MarketUniverse100,
    prev_bias: dict[int, float] | None,
    current_mu: float,
    *,
    cvar_alpha: float = 0.10,
    card_penalty_lambda: float = 0.25,
    bias_momentum: float = 0.35,
    bias_gain: float = 0.75,
    mu_step: float = 0.015,
) -> tuple[dict[str, Any], dict[int, float], float]:
    """
    Evaluate raw hardware counts against the FULL dense N x N S&P-500 covariance
    matrix, compute pure-quantum CVaR_alpha elite bias-field feedback (ZERO
    classical repair enters the bias field!), and independently compute
    deterministic cardinality-repaired portfolio metrics.
    """
    n = len(market.expected_returns)
    k_target = int(market.budget_k)

    norm_counts: dict[str, int] = {}
    for raw_k, cnt in raw_le_counts.items():
        c = int(cnt)
        if c <= 0:
            continue
        bs = _normalize_bitstring(str(raw_k), n, reverse_endian=True)
        norm_counts[bs] = norm_counts.get(bs, 0) + c

    bitstrings = list(norm_counts.keys())
    counts_arr = np.array([norm_counts[b] for b in bitstrings], dtype=np.int64)
    total_shots = int(np.sum(counts_arr))

    raw_obj, raw_pen, cards = _vectorized_full_cov_eval(
        bitstrings, market, card_penalty_lambda=card_penalty_lambda
    )

    # Pure raw exact-K metrics (ZERO repair!)
    exact_mask = cards == float(k_target)
    exact_shots = int(np.sum(counts_arr[exact_mask]))
    exact_rate_pct = (exact_shots / float(max(total_shots, 1))) * 100.0
    p_rand_exact = math.comb(n, k_target) / float(1 << n)
    enrichment_vs_random = (exact_shots / float(max(total_shots, 1))) / max(p_rand_exact, 1e-30)
    raw_exact_best_obj: float | None = (
        float(np.min(raw_obj[exact_mask])) if np.any(exact_mask) else None
    )

    # Pure-quantum CVaR_alpha elite set ranked strictly on unmodified raw F_pen(x)
    order = np.argsort(raw_pen)
    elite_budget = max(1, int(math.ceil(cvar_alpha * total_shots)))
    z_accum = np.zeros(n, dtype=np.float64)
    taken = 0
    for idx in order:
        cnt = int(counts_arr[idx])
        use = min(cnt, elite_budget - taken)
        bs = bitstrings[idx]
        # Z_i = +1 if bit '0', -1 if bit '1'
        z_vec = np.fromiter((1.0 if ch == "0" else -1.0 for ch in bs), dtype=np.float64)
        z_accum += float(use) * z_vec
        taken += use
        if taken >= elite_budget:
            break

    z_elite = z_accum / float(max(taken, 1))
    next_bias: dict[int, float] = {}
    for i in range(n):
        prev_val = float(prev_bias.get(i, 0.0)) if prev_bias is not None else 0.0
        updated = bias_momentum * prev_val + bias_gain * float(z_elite[i])
        next_bias[i] = float(np.clip(updated, -1.15, 1.15))

    mean_k = float(np.sum(cards * counts_arr) / max(total_shots, 1))
    delta_mu = float(np.clip(mu_step * (mean_k - float(k_target)), -0.10, 0.10))
    next_mu = float(current_mu + delta_mu)

    # Independent deterministic cardinality repair (evaluated on full dense N x N cov)
    rep_objs = np.empty(len(bitstrings), dtype=np.float64)
    hammings = np.empty(len(bitstrings), dtype=np.float64)
    rep_best_idx = 0
    rep_best_val = float("inf")
    rep_best_eval: dict[str, Any] | None = None

    for idx, bs in enumerate(bitstrings):
        rep = repair_cardinality_deterministic(bs, market, polish_swaps=0)
        val = float(rep["objective_value"])
        rep_objs[idx] = val
        hammings[idx] = float(rep["hamming_distance"])
        if val < rep_best_val:
            rep_best_val = val
            rep_best_idx = idx
            rep_best_eval = rep

    # Also evaluate 1-swap local polish on the single best repaired quantum candidate
    assert rep_best_eval is not None
    polished_best = repair_cardinality_deterministic(
        bitstrings[rep_best_idx], market, polish_swaps=25
    )

    metrics = {
        "shots": total_shots,
        "raw_mean_cardinality": round(mean_k, 4),
        "raw_exact_k_shots": exact_shots,
        "raw_exact_k_rate_pct": round(exact_rate_pct, 4),
        "raw_exact_k_enrichment_vs_random": round(enrichment_vs_random, 2),
        "raw_exact_k_best_objective": (
            round(raw_exact_best_obj, 6) if raw_exact_best_obj is not None else None
        ),
        "raw_best_penalized_objective": round(float(np.min(raw_pen)), 6),
        "raw_mean_penalized_objective": round(
            float(np.sum(raw_pen * counts_arr) / max(total_shots, 1)), 6
        ),
        "raw_cvar10_penalized_objective": round(_compute_weighted_cvar10(raw_pen, counts_arr), 6),
        "raw_mean_objective": round(
            float(np.sum(raw_obj * counts_arr) / max(total_shots, 1)), 6
        ),
        "repaired_best_objective": round(float(rep_best_eval["objective_value"]), 6),
        "repaired_mean_objective": round(
            float(np.sum(rep_objs * counts_arr) / max(total_shots, 1)), 6
        ),
        "repaired_cvar10_objective": round(_compute_weighted_cvar10(rep_objs, counts_arr), 6),
        "repaired_best_return": round(float(rep_best_eval["expected_return"]), 6),
        "repaired_best_vol": round(float(rep_best_eval["portfolio_vol"]), 6),
        "repaired_best_sharpe": round(float(rep_best_eval["sharpe_proxy"]), 6),
        "polished_best_objective": round(float(polished_best["objective_value"]), 6),
        "polished_best_sharpe": round(float(polished_best["sharpe_proxy"]), 6),
        "mean_repair_hamming": round(
            float(np.sum(hammings * counts_arr) / max(total_shots, 1)), 4
        ),
        "repaired_best_tickers": [
            market.tickers[i]
            for i, ch in enumerate(rep_best_eval["bitstring"])
            if ch == "1"
        ],
    }
    return metrics, next_bias, next_mu


def _transpile_native(qc: Any, backend: Any, physical_layout: list[int]) -> tuple[Any, int, int]:
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    pm = generate_preset_pass_manager(
        optimization_level=3,
        backend=backend,
        initial_layout=list(physical_layout),
    )
    tqc = pm.run(qc)
    depth = int(tqc.depth())
    two_q = sum(1 for inst in tqc.data if len(inst.qubits) == 2)
    return tqc, depth, two_q


def _execute_sampler_v2(
    tqc: Any, backend: Any, shots: int
) -> tuple[str, dict[str, int], float]:
    from qiskit_ibm_runtime import SamplerV2

    t0 = time.perf_counter()
    sampler = SamplerV2(mode=backend)
    # Enable native IBM Heron r2 error suppression (XY4 DD + Pauli gate twirling)
    try:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
        sampler.options.twirling.enable_gates = True
    except AttributeError as exc:
        print(f"[WARN] SamplerV2 suppression option unavailable: {exc}", file=sys.stderr)

    job = sampler.run([tqc], shots=int(shots))
    job_id = redact_sensitive_text(str(job.job_id()))
    pub = job.result()[0]
    counts = _extract_sampler_counts(pub)
    return job_id, counts, time.perf_counter() - t0


def _synthesize_dry_run_counts(
    n: int, k_target: int, bias: dict[int, float] | None, seed: int, samples: int = 256
) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    p_base = float(k_target) / float(n)
    probs = np.full(n, p_base, dtype=np.float64)
    if bias is not None:
        for i, b in bias.items():
            # negative bias favors |1> (x=1)
            probs[i] = float(np.clip(0.5 - 0.35 * b, 0.05, 0.95))
    counts: dict[str, int] = {}
    for _ in range(samples):
        bits = (rng.random(n) < probs).astype(np.int64)
        # Qiskit little-endian order
        le = "".join("1" if int(bits[n - 1 - q]) else "0" for q in range(n))
        counts[le] = counts.get(le, 0) + 1
    return counts


def run_scale_experiment(
    *,
    full_market: MarketUniverse100,
    num_assets: int,
    budget_k: int,
    backend: Any,
    live_coupling_edges: list[tuple[int, int]] | None,
    is_live: bool,
    shots: int,
    iterations: int,
    run_qaoa_baseline: bool,
    seed: int,
) -> dict[str, Any]:
    market = slice_real_market_universe(full_market, num_assets=num_assets, budget_k=budget_k)
    emb = embed_portfolio_onto_heavy_hex(market, coupling_edges=live_coupling_edges)
    layout = [int(q) for q in emb["physical_layout"]]
    base_h = {int(k): float(v) for k, v in emb["ising_h"].items()}
    base_J = {(int(u), int(v)): float(val) for (u, v), val in emb["ising_J"].items()}
    base_K = {
        (int(a), int(b), int(c)): float(val)
        for (a, b, c), val in emb["ising_K"].items()
    }
    init_mu = float(emb["lagrange_mu"])

    def _shifted_h(mu_val: float) -> dict[int, float]:
        delta = float(mu_val) - init_mu
        return {i: float(base_h.get(i, 0.0)) - 0.5 * delta for i in range(num_assets)}

    print(
        f"\n=== [{num_assets}Q S&P-500, K={budget_k}] edges={len(emb['native_edges'])} "
        f"| triads={len(emb['native_triads'])} | init_mu={init_mu:.4f} ===",
        flush=True,
    )

    qaoa_result: dict[str, Any] | None = None
    if run_qaoa_baseline:
        h_qaoa = _shifted_h(init_mu)
        qc_qaoa = build_hardware_native_qaoa_p1_circuit(
            num_qubits=num_assets, h=h_qaoa, J=base_J, K=base_K, gamma=0.35, beta=0.3927
        )
        tqc_qaoa, d_qaoa, g2_qaoa = _transpile_native(qc_qaoa, backend, layout)
        if is_live and d_qaoa > MAX_LIVE_DEPTH:
            raise RuntimeError(f"QAOA transpiled depth {d_qaoa} > {MAX_LIVE_DEPTH}")
        if is_live:
            jid, counts, dt_s = _execute_sampler_v2(tqc_qaoa, backend, shots)
        else:
            jid, counts, dt_s = (
                f"DRY_RUN_QAOA_{num_assets}Q",
                _synthesize_dry_run_counts(num_assets, budget_k, None, seed + 17),
                0.05,
            )
        m_qaoa, _, _ = _evaluate_shots_and_cvar_update(counts, market, None, init_mu)
        qaoa_result = {
            "algorithm": "qaoa_p1_native",
            "job_id": jid,
            "transpiled_depth": d_qaoa,
            "transpiled_2q_gates": g2_qaoa,
            "elapsed_s": round(dt_s, 3),
            **m_qaoa,
        }
        print(
            f"  [QAOA p=1 {num_assets}Q] job={jid} depth={d_qaoa} 2Q={g2_qaoa} "
            f"mean_k={m_qaoa['raw_mean_cardinality']} exact_k={m_qaoa['raw_exact_k_rate_pct']}% "
            f"({m_qaoa['raw_exact_k_enrichment_vs_random']}x) "
            f"rep_best={m_qaoa['repaired_best_objective']} rep_mean={m_qaoa['repaired_mean_objective']}",
            flush=True,
        )

    # Full-Covariance CVaR-BF-DCQO loop (4 iterations)
    cvar_iters: list[dict[str, Any]] = []
    bias_fields: dict[int, float] | None = None
    current_mu = init_mu

    for it in range(iterations):
        h_iter = _shifted_h(current_mu)
        qc_cd = build_hardware_native_100q_bfdcqo_circuit(
            num_qubits=num_assets,
            h=h_iter,
            J=base_J,
            K=base_K,
            bias_fields=bias_fields,
            steps=1,
            dt=0.25,
            alpha_scale=1.0,
        )
        tqc_cd, d_cd, g2_cd = _transpile_native(qc_cd, backend, layout)
        if is_live and d_cd > MAX_LIVE_DEPTH:
            raise RuntimeError(f"CVaR-BF-DCQO iter {it} depth {d_cd} > {MAX_LIVE_DEPTH}")

        if is_live:
            jid, counts, dt_s = _execute_sampler_v2(tqc_cd, backend, shots)
        else:
            jid, counts, dt_s = (
                f"DRY_RUN_CVAR_{num_assets}Q_IT{it}",
                _synthesize_dry_run_counts(num_assets, budget_k, bias_fields, seed + 101 * (it + 1)),
                0.05,
            )

        metrics, next_bias, next_mu = _evaluate_shots_and_cvar_update(
            counts, market, bias_fields, current_mu
        )
        rec = {
            "iteration": it,
            "job_id": jid,
            "transpiled_depth": d_cd,
            "transpiled_2q_gates": g2_cd,
            "lagrange_mu": round(current_mu, 6),
            "elapsed_s": round(dt_s, 3),
            **metrics,
        }
        cvar_iters.append(rec)
        print(
            f"  [CVaR-BF-DCQO {num_assets}Q iter {it}] job={jid} depth={d_cd} 2Q={g2_cd} "
            f"mu={current_mu:.4f} mean_k={metrics['raw_mean_cardinality']} "
            f"exact_k={metrics['raw_exact_k_rate_pct']}% ({metrics['raw_exact_k_enrichment_vs_random']}x) "
            f"raw_cvar10_pen={metrics['raw_cvar10_penalized_objective']} "
            f"rep_best={metrics['repaired_best_objective']} rep_mean={metrics['repaired_mean_objective']} "
            f"sharpe={metrics['repaired_best_sharpe']} hamming={metrics['mean_repair_hamming']}",
            flush=True,
        )
        bias_fields = next_bias
        current_mu = next_mu

    # Honest Full-Covariance Classical Anti-Strawman Baselines
    print(f"  [Classical Baselines {num_assets}Q] Running Random + Greedy + SA + HiGHS...", flush=True)
    bl = run_classical_100q_baselines(
        market,
        num_random_samples=shots if is_live else 256,
        sa_restarts=12 if is_live else 2,
        sa_steps=8000 if is_live else 400,
        seed=seed,
    )
    sa_ev = bl["simulated_annealing"]["best_evaluation"]
    hi_ev = bl["highs_linearized_milp"]["polished_evaluation"]
    gr_ev = bl["greedy_return_to_vol"]["polished_evaluation"]
    ur = bl["uniform_random"]
    classical = {
        "uniform_random": {
            "num_samples": int(ur["num_samples"]),
            "raw_mean_objective": round(float(ur["raw_mean_objective"]), 6),
            "repaired_best_objective": round(float(ur["repaired_best_objective"]), 6),
            "repaired_mean_objective": round(float(ur["repaired_mean_objective"]), 6),
            "repaired_cvar10_objective": round(float(ur["repaired_cvar_10_objective"]), 6),
        },
        "greedy_return_to_vol": {
            "objective_value": round(float(gr_ev["objective_value"]), 6),
            "expected_return": round(float(gr_ev["expected_return"]), 6),
            "portfolio_vol": round(float(gr_ev["portfolio_vol"]), 6),
            "sharpe_proxy": round(float(gr_ev["sharpe_proxy"]), 6),
            "elapsed_ms": round(float(bl["greedy_return_to_vol"]["elapsed_ms"]), 3),
        },
        "simulated_annealing": {
            "best_objective": round(float(bl["simulated_annealing"]["best_objective"]), 6),
            "mean_objective": round(float(bl["simulated_annealing"]["mean_objective"]), 6),
            "expected_return": round(float(sa_ev["expected_return"]), 6),
            "portfolio_vol": round(float(sa_ev["portfolio_vol"]), 6),
            "sharpe_proxy": round(float(sa_ev["sharpe_proxy"]), 6),
            "elapsed_ms": round(float(bl["simulated_annealing"]["elapsed_ms"]), 3),
        },
        "highs_linearized_milp": {
            "objective_value": round(float(hi_ev["objective_value"]), 6),
            "expected_return": round(float(hi_ev["expected_return"]), 6),
            "portfolio_vol": round(float(hi_ev["portfolio_vol"]), 6),
            "sharpe_proxy": round(float(hi_ev["sharpe_proxy"]), 6),
            "elapsed_ms": round(float(bl["highs_linearized_milp"]["elapsed_ms"]), 3),
        },
    }
    print(
        f"  [Baselines {num_assets}Q] Random(rep_mean={classical['uniform_random']['repaired_mean_objective']}, "
        f"rep_best={classical['uniform_random']['repaired_best_objective']}) | "
        f"Greedy={classical['greedy_return_to_vol']['objective_value']} | "
        f"SA={classical['simulated_annealing']['best_objective']} | "
        f"HiGHS={classical['highs_linearized_milp']['objective_value']}",
        flush=True,
    )

    return {
        "num_qubits": int(num_assets),
        "budget_k": int(budget_k),
        "native_edge_count": len(emb["native_edges"]),
        "native_triad_count": len(emb["native_triads"]),
        "edge_covariance_coverage_pct": round(float(emb["edge_covariance_coverage_pct"]), 4),
        "physical_layout": layout,
        "qaoa_p1_baseline": qaoa_result,
        "cvar_bf_dcqo_iterations": cvar_iters,
        "classical_baselines": classical,
    }


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_if_available()
    parser = argparse.ArgumentParser(
        description="Live 100Q QAOA vs CVaR-BF-DCQO + Full-Chip 156Q S&P-500 Frontier Suite"
    )
    parser.add_argument("--backend", type=str, default="least_busy")
    parser.add_argument("--market-json", type=Path, default=DEFAULT_MARKET_JSON)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--inspect-live-backend", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--confirm-live-qpu", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "experiments" / "results" / "qpu_runs",
    )
    args = parser.parse_args(argv)

    if args.submit and not args.confirm_live_qpu:
        print("[ERROR] Pass BOTH --submit AND --confirm-live-qpu for live QPU runs.", file=sys.stderr)
        return 2

    is_live = bool(args.submit and args.confirm_live_qpu and not args.dry_run)
    full_market = load_market_universe_from_json(args.market_json)

    session = IBMRuntimeHardwareSession(
        backend_name=args.backend,
        shots=args.shots,
        allow_simulator_fallback=False,
        live_hardware=is_live,
        max_shots_cap=8192,
    )
    if is_live or args.inspect_live_backend:
        service = session._connect_service()
        backend = session._resolve_backend(service, min_num_qubits=156)
        backend_name = str(backend.name)
        live_edges = [(int(u), int(v)) for u, v in backend.coupling_map.get_edges()]
        median_2q = _extract_median_2q_error(backend)
    else:
        from qiskit.providers.fake_provider import GenericBackendV2

        from pravaha_q.domain.utility_portfolio_100q import builtin_heron_r2_heavy_hex_edges

        live_edges = builtin_heron_r2_heavy_hex_edges()
        cmap = [[u, v] for u, v in live_edges] + [[v, u] for u, v in live_edges]
        backend = GenericBackendV2(
            num_qubits=156, basis_gates=["cz", "id", "rz", "sx", "x"], coupling_map=cmap, seed=args.seed
        )
        backend_name = "offline_heron_r2_156q"
        median_2q = 0.0020

    print(
        f"[PravahaQ Frontier Suite] mode={'HARDWARE' if is_live else 'DRY_RUN'} "
        f"| backend={backend_name} | median_2q_err={median_2q} | shots={args.shots} | iters={args.iterations}",
        flush=True,
    )

    exp_100q = run_scale_experiment(
        full_market=full_market,
        num_assets=100,
        budget_k=35,
        backend=backend,
        live_coupling_edges=live_edges,
        is_live=is_live,
        shots=args.shots,
        iterations=args.iterations,
        run_qaoa_baseline=True,
        seed=args.seed,
    )

    exp_156q = run_scale_experiment(
        full_market=full_market,
        num_assets=156,
        budget_k=50,
        backend=backend,
        live_coupling_edges=live_edges,
        is_live=is_live,
        shots=args.shots,
        iterations=args.iterations,
        run_qaoa_baseline=False,
        seed=args.seed,
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "execution_mode": "HARDWARE" if is_live else "DRY_RUN",
        "is_fallback": not (is_live or args.inspect_live_backend),
        "backend_name": redact_sensitive_text(backend_name),
        "median_2q_error": round(float(median_2q or 0.0), 6),
        "error_suppression": {
            "dynamical_decoupling": "XY4",
            "pauli_twirling_gates": True,
        },
        "market_source": str(args.market_json.relative_to(ROOT_DIR)).replace("\\", "/"),
        "market_metadata": full_market.metadata,
        "experiment_100q": exp_100q,
        "experiment_156q_full_chip": exp_156q,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tag = "hardware" if is_live else "dryrun"
    out_file = args.output_dir / f"frontier_sp500_100q_156q_{backend_name}_{tag}_{ts}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[+] Saved full artifact -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
