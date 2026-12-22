"""
PravahaQ — 100-Qubit Hardware-Native BF-DCQO Portfolio Utility Runner CLI
=========================================================================
Runs a shot-guarded, 2-iteration closed-loop Bias-Field Digitized Counterdiabatic
Quantum Optimization (BF-DCQO) portfolio experiment on IBM Heron r2 heavy-hex
topologies:
  - Iteration 0: Pure counterdiabatic ansatz -> measure `<Z_i>` & mean cardinality
    -> update damped longitudinal bias fields `h_bias` & Lagrange multiplier `mu`.
  - Iteration 1: Feedback-tilted counterdiabatic ansatz with updated `h_bias` & `mu`.

Safety Protocol:
  - Defaults to `--dry-run` (0 QPU shots consumed).
  - Live hardware submission requires BOTH `--submit` AND `--confirm-live-qpu`.
  - Rejects `--shots <= 0` or `--shots > --max-shots-cap` before touching hardware.
  - Aborts live submission if `transpiled_depth > 120` (SWAP-blowup guardrail).
  - Redacts all IBM Quantum API tokens and `crn:v1:...` strings from logs & JSON.

Examples:
  # Default safe offline dry-run (0 shots):
  python experiments/run_ibm_100q_portfolio_utility.py --dry-run

  # Live IBM Heron r2 submission (explicit dual-flag confirmation):
  python experiments/run_ibm_100q_portfolio_utility.py --backend ibm_fez \
      --shots 2048 --iterations 2 --submit --confirm-live-qpu
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pravaha_q.solvers.ibm_runtime_hardware import (  # noqa: E402
    IBMRuntimeHardwareSession,
    _extract_median_2q_error,
    _extract_sampler_counts,
)
from pravaha_q.solvers.utility_100q_bfdcqo import (  # noqa: E402
    build_hardware_native_100q_bfdcqo_circuit,
    compute_marginals_and_bias_update,
    redact_sensitive_text,
)

SCHEMA_VERSION = "pravahaq.utility_100q_portfolio.v1"
MAX_LIVE_TRANSPILED_DEPTH = 120
MAX_ITERATIONS_CAP = 3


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


@dataclass(frozen=True)
class UtilityPortfolio100QInstance:
    """Sparse heavy-hex 100-qubit portfolio instance with native edges and triads."""

    num_assets: int
    budget_k: int
    seed: int
    expected_returns: np.ndarray
    asset_vols: np.ndarray
    native_edges: tuple[tuple[int, int], ...]
    native_triads: tuple[tuple[int, int, int], ...]
    edge_covariances: dict[tuple[int, int], float]
    triad_tail_couplings: dict[tuple[int, int, int], float]
    physical_layout: list[int]
    risk_aversion: float = 0.75
    tail_risk_weight: float = 0.20
    source_module: str = "internal_fallback"
    market: Any | None = None
    initial_lagrange_mu: float = 0.12
    base_ising_h: dict[int, float] | None = None
    base_ising_J: dict[tuple[int, int], float] | None = None
    base_ising_K: dict[tuple[int, int, int], float] | None = None

    def evaluate_portfolio(
        self, bitstring: str
    ) -> tuple[float, float, float, float]:
        """
        Evaluate a big-endian binary portfolio selection `x in {0, 1}^N`.
        Returns `(objective_value, expected_return, portfolio_vol, sharpe_proxy)`.
        Lower `objective_value` is better.
        """
        if self.market is not None:
            from pravaha_q.domain.utility_portfolio_100q import (
                evaluate_full_covariance_portfolio,
            )

            ev = evaluate_full_covariance_portfolio(bitstring, self.market)
            return (
                float(ev["objective_value"]),
                float(ev["expected_return"]),
                float(ev["portfolio_vol"]),
                float(ev["sharpe_proxy"]),
            )

        x = np.fromiter((1.0 if ch == "1" else 0.0 for ch in bitstring), dtype=np.float64)
        k_sel = max(float(np.sum(x)), 1.0)
        weights = x / k_sel

        exp_return = float(np.dot(weights, self.expected_returns))
        var_diag = float(np.sum((weights * self.asset_vols) ** 2))
        var_cov = 0.0
        for (u, v), cov_uv in self.edge_covariances.items():
            if x[u] > 0.5 and x[v] > 0.5:
                var_cov += 2.0 * cov_uv * weights[u] * weights[v]
        portfolio_var = max(var_diag + var_cov, 1e-8)
        portfolio_vol = math.sqrt(portfolio_var)
        sharpe_proxy = exp_return / max(portfolio_vol, 1e-8)

        # Unnormalized sparse HUBO objective (minimized)
        linear_term = float(
            np.dot(
                -self.expected_returns + self.risk_aversion * (self.asset_vols**2),
                x,
            )
        )
        quad_term = 0.0
        for (u, v), cov_uv in self.edge_covariances.items():
            if x[u] > 0.5 and x[v] > 0.5:
                quad_term += 2.0 * self.risk_aversion * cov_uv
        cubic_term = 0.0
        for (c, u, v), kappa in self.triad_tail_couplings.items():
            if x[c] > 0.5 and x[u] > 0.5 and x[v] > 0.5:
                cubic_term += self.tail_risk_weight * kappa

        objective = linear_term + quad_term + cubic_term
        return objective, exp_return, portfolio_vol, sharpe_proxy

    def build_ising_terms(
        self, lagrange_mu: float
    ) -> tuple[
        dict[int, float],
        dict[tuple[int, int], float],
        dict[tuple[int, int, int], float],
    ]:
        """
        Build strictly hardware-native Ising coefficients `(h, J, K)` for
        Lagrange cardinality multiplier `lagrange_mu`. Every `(u, v)` in `J`
        belongs to `native_edges` and every `(c, u, v)` in `K` is a native
        degree-3 star triad, ensuring zero SWAP overhead on IBM Heron r2.
        """
        if (
            self.base_ising_h is not None
            and self.base_ising_J is not None
            and self.base_ising_K is not None
        ):
            delta_mu = float(lagrange_mu) - float(self.initial_lagrange_mu)
            h_shifted = {
                i: float(self.base_ising_h.get(i, 0.0)) - 0.5 * delta_mu
                for i in range(self.num_assets)
            }
            return h_shifted, dict(self.base_ising_J), dict(self.base_ising_K)

        h: dict[int, float] = {}
        for i in range(self.num_assets):
            lin_i = (
                -float(self.expected_returns[i])
                + self.risk_aversion * float(self.asset_vols[i] ** 2)
                + float(lagrange_mu)
            )
            h[i] = -0.5 * lin_i

        j_map: dict[tuple[int, int], float] = {}
        for (u, v), cov_uv in self.edge_covariances.items():
            q_uv = 2.0 * self.risk_aversion * float(cov_uv)
            h[u] = h.get(u, 0.0) - 0.25 * q_uv
            h[v] = h.get(v, 0.0) - 0.25 * q_uv
            j_map[(u, v)] = j_map.get((u, v), 0.0) + 0.25 * q_uv

        k_map: dict[tuple[int, int, int], float] = {}
        for (c, u, v), kappa in self.triad_tail_couplings.items():
            t_cuv = self.tail_risk_weight * float(kappa)
            # Keep 2-body couplings strictly on native star edges (c, u) & (c, v)
            w8 = 0.125 * t_cuv
            h[c] = h.get(c, 0.0) - w8
            h[u] = h.get(u, 0.0) - w8
            h[v] = h.get(v, 0.0) - w8
            e_cu = (min(c, u), max(c, u))
            e_cv = (min(c, v), max(c, v))
            if e_cu in j_map:
                j_map[e_cu] += w8
            if e_cv in j_map:
                j_map[e_cv] += w8
            k_map[(c, u, v)] = -w8

        return h, j_map, k_map


def build_heavy_hex_sparse_graph(
    num_qubits: int,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int, int], ...]]:
    """
    Build a connected, bipartite, degree-<=3 heavy-hex subgraph on `num_qubits`
    qubits with native edges and native degree-3 star triads `(center, u, v)`.
    """
    n = max(int(num_qubits), 4)
    edges: list[tuple[int, int]] = [(i, i + 1) for i in range(n - 1)]
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    # Add non-overlapping bridge struts so every endpoint has degree exactly 3
    used_bridge_nodes: set[int] = set()
    stride = 11
    span = 8
    for u in range(2, n - span, stride):
        v = u + span
        if (
            u not in used_bridge_nodes
            and v not in used_bridge_nodes
            and len(adj[u]) < 3
            and len(adj[v]) < 3
        ):
            edges.append((u, v))
            adj[u].append(v)
            adj[v].append(u)
            used_bridge_nodes.add(u)
            used_bridge_nodes.add(v)

    triads: list[tuple[int, int, int]] = []
    for center in range(n):
        neighbors = sorted(adj[center])
        if len(neighbors) == 3:
            triads.append((center, neighbors[0], neighbors[2]))

    return tuple(sorted(set(edges))), tuple(triads)


def _try_load_external_domain_instance(
    num_assets: int,
    budget_k: int,
    seed: int,
    coupling_edges: list[tuple[int, int]] | None = None,
) -> UtilityPortfolio100QInstance | None:
    """
    Integrate cleanly with `pravaha_q.domain.utility_portfolio_100q` if merged,
    returning `None` to trigger the standalone fallback otherwise.
    """
    try:
        mod = importlib.import_module("pravaha_q.domain.utility_portfolio_100q")
    except ImportError:
        return None

    gen_fn = getattr(mod, "generate_100_asset_market_universe", None)
    emb_fn = getattr(mod, "embed_portfolio_onto_heavy_hex", None)
    if callable(gen_fn) and callable(emb_fn):
        num_sectors = 10 if num_assets >= 10 else max(2, num_assets // 2)
        market = gen_fn(
            num_assets=int(num_assets),
            budget_k=int(budget_k),
            num_sectors=num_sectors,
            seed=int(seed),
        )
        emb = emb_fn(market, coupling_edges=coupling_edges)
        edges = tuple((int(u), int(v)) for u, v in emb["native_edges"])
        triads = tuple((int(c), int(u), int(v)) for c, u, v in emb["native_triads"])
        edge_covs = {
            (u, v): float(market.covariance_matrix[u, v]) for u, v in edges
        }
        triad_couplings = {
            (c, u, v): float(
                market.cubic_sector_triads.get(tuple(sorted((c, u, v))), 0.0)
            )
            for c, u, v in triads
        }
        return UtilityPortfolio100QInstance(
            num_assets=int(num_assets),
            budget_k=int(budget_k),
            seed=int(seed),
            expected_returns=np.asarray(market.expected_returns, dtype=np.float64),
            asset_vols=np.sqrt(
                np.maximum(np.diag(market.covariance_matrix), 1e-12)
            ),
            native_edges=edges,
            native_triads=triads,
            edge_covariances=edge_covs,
            triad_tail_couplings=triad_couplings,
            physical_layout=[int(q) for q in emb["physical_layout"]],
            risk_aversion=float(market.risk_aversion),
            source_module="pravaha_q.domain.utility_portfolio_100q",
            market=market,
            initial_lagrange_mu=float(emb["lagrange_mu"]),
            base_ising_h={int(k): float(v) for k, v in emb["ising_h"].items()},
            base_ising_J={
                (int(u), int(v)): float(val) for (u, v), val in emb["ising_J"].items()
            },
            base_ising_K={
                (int(a), int(b), int(c)): float(val)
                for (a, b, c), val in emb["ising_K"].items()
            },
        )
    return None


def build_portfolio_instance(
    num_assets: int,
    budget_k: int,
    seed: int,
    coupling_edges: list[tuple[int, int]] | None = None,
) -> UtilityPortfolio100QInstance:
    """Build 100Q portfolio instance from domain module if available, else fallback."""
    external = _try_load_external_domain_instance(
        num_assets, budget_k, seed, coupling_edges=coupling_edges
    )
    if external is not None:
        return external

    rng = np.random.default_rng(seed)
    n = int(num_assets)
    edges, triads = build_heavy_hex_sparse_graph(n)

    expected_returns = rng.uniform(0.05, 0.22, size=n)
    asset_vols = rng.uniform(0.11, 0.30, size=n)

    edge_covariances: dict[tuple[int, int], float] = {}
    for u, v in edges:
        corr = float(rng.uniform(-0.15, 0.45))
        edge_covariances[(u, v)] = corr * float(asset_vols[u] * asset_vols[v])

    triad_tail_couplings: dict[tuple[int, int, int], float] = {}
    for c, u, v in triads:
        triad_tail_couplings[(c, u, v)] = float(rng.uniform(-0.02, 0.06))

    return UtilityPortfolio100QInstance(
        num_assets=n,
        budget_k=int(budget_k),
        seed=int(seed),
        expected_returns=expected_returns,
        asset_vols=asset_vols,
        native_edges=edges,
        native_triads=triads,
        edge_covariances=edge_covariances,
        triad_tail_couplings=triad_tail_couplings,
        physical_layout=list(range(n)),
        source_module="internal_fallback",
    )


def repair_bitstring_cardinality(
    bitstring: str, instance: UtilityPortfolio100QInstance, *, polish_swaps: int = 0
) -> tuple[str, int]:
    """
    Deterministic greedy cardinality repair to exact `budget_k` assets.
    Returns `(repaired_bitstring, hamming_distance)`.
    """
    if instance.market is not None:
        from pravaha_q.domain.utility_portfolio_100q import (
            repair_cardinality_deterministic,
        )

        rep = repair_cardinality_deterministic(
            bitstring, instance.market, polish_swaps=polish_swaps
        )
        return str(rep["bitstring"]), int(rep["hamming_distance"])

    bits = [1 if ch == "1" else 0 for ch in bitstring]
    n = instance.num_assets
    k_target = instance.budget_k
    current_k = sum(bits)
    if current_k == k_target:
        return bitstring, 0

    # Score assets by marginal linear desirability (higher = better to include)
    scores = instance.expected_returns - instance.risk_aversion * (
        instance.asset_vols**2
    )
    hamming = 0

    if current_k < k_target:
        zero_indices = [i for i in range(n) if bits[i] == 0]
        zero_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)
        need = k_target - current_k
        for idx in zero_indices[:need]:
            bits[idx] = 1
            hamming += 1
    else:
        one_indices = [i for i in range(n) if bits[i] == 1]
        one_indices.sort(key=lambda idx: float(scores[idx]))
        excess = current_k - k_target
        for idx in one_indices[:excess]:
            bits[idx] = 0
            hamming += 1

    return "".join("1" if b else "0" for b in bits), hamming


def _compute_weighted_cvar10(values_and_counts: list[tuple[float, int]]) -> float:
    """Compute CVaR_10% (mean of the best/lowest 10% tail) over weighted samples."""
    if not values_and_counts:
        return 0.0
    ordered = sorted(values_and_counts, key=lambda pair: pair[0])
    total = sum(cnt for _, cnt in ordered)
    if total <= 0:
        return 0.0
    tail_budget = max(1, int(math.ceil(0.10 * total)))
    taken = 0
    acc = 0.0
    for val, cnt in ordered:
        use = min(cnt, tail_budget - taken)
        acc += val * use
        taken += use
        if taken >= tail_budget:
            break
    return acc / float(max(taken, 1))


def compute_classical_baselines(
    instance: UtilityPortfolio100QInstance,
    *,
    full_budget: bool = False,
) -> dict[str, Any]:
    """Compute fast, deterministic classical baselines for the 100Q instance."""
    if instance.market is not None:
        from pravaha_q.domain.utility_portfolio_100q import (
            run_classical_100q_baselines,
        )

        raw = run_classical_100q_baselines(
            instance.market,
            num_random_samples=2048 if full_budget else 128,
            sa_restarts=12 if full_budget else 2,
            sa_steps=6000 if full_budget else 400,
            seed=instance.seed,
        )
        ur = raw["uniform_random"]
        gr = raw["greedy_return_to_vol"]
        gr_ev = gr["polished_evaluation"]
        sa = raw["simulated_annealing"]
        sa_ev = sa["best_evaluation"]
        hm = raw["highs_linearized_milp"]
        hm_ev = hm["polished_evaluation"]
        return {
            "uniform_random": {
                "best_objective": round(float(ur["raw_best_objective"]), 6),
                "mean_objective": round(float(ur["raw_mean_objective"]), 6),
                "repaired_best_objective": round(float(ur["repaired_best_objective"]), 6),
                "repaired_mean_objective": round(float(ur["repaired_mean_objective"]), 6),
            },
            "greedy_return_to_vol": {
                "objective_value": round(float(gr_ev["objective_value"]), 6),
                "expected_return": round(float(gr_ev["expected_return"]), 6),
                "portfolio_vol": round(float(gr_ev["portfolio_vol"]), 6),
                "sharpe_proxy": round(float(gr_ev["sharpe_proxy"]), 6),
                "elapsed_ms": round(float(gr["elapsed_ms"]), 3),
            },
            "simulated_annealing": {
                "best_objective": round(float(sa["best_objective"]), 6),
                "mean_objective": round(float(sa["mean_objective"]), 6),
                "expected_return": round(float(sa_ev["expected_return"]), 6),
                "portfolio_vol": round(float(sa_ev["portfolio_vol"]), 6),
                "sharpe_proxy": round(float(sa_ev["sharpe_proxy"]), 6),
                "elapsed_ms": round(float(sa["elapsed_ms"]), 3),
            },
            "highs_linearized_milp": {
                "objective_value": round(float(hm_ev["objective_value"]), 6),
                "expected_return": round(float(hm_ev["expected_return"]), 6),
                "portfolio_vol": round(float(hm_ev["portfolio_vol"]), 6),
                "sharpe_proxy": round(float(hm_ev["sharpe_proxy"]), 6),
                "elapsed_ms": round(float(hm["elapsed_ms"]), 3),
            },
        }

    n = instance.num_assets
    k = instance.budget_k
    rng = np.random.default_rng(instance.seed + 1009)

    # 1. Uniform random baseline
    raw_objs: list[float] = []
    rep_objs: list[float] = []
    for _ in range(256):
        bits = rng.integers(0, 2, size=n)
        bstr = "".join("1" if int(b) else "0" for b in bits)
        raw_obj, _, _, _ = instance.evaluate_portfolio(bstr)
        rep_bstr, _ = repair_bitstring_cardinality(bstr, instance)
        rep_obj, _, _, _ = instance.evaluate_portfolio(rep_bstr)
        raw_objs.append(raw_obj)
        rep_objs.append(rep_obj)

    uniform_random = {
        "best_objective": round(float(min(raw_objs)), 6),
        "mean_objective": round(float(np.mean(raw_objs)), 6),
        "repaired_best_objective": round(float(min(rep_objs)), 6),
        "repaired_mean_objective": round(float(np.mean(rep_objs)), 6),
    }

    # 2. Greedy return-to-vol baseline
    t0 = time.perf_counter()
    ratios = instance.expected_returns / np.maximum(instance.asset_vols, 1e-8)
    top_k = np.argsort(ratios)[::-1][:k]
    greedy_bits = ["0"] * n
    for idx in top_k:
        greedy_bits[int(idx)] = "1"
    greedy_bstr = "".join(greedy_bits)
    g_obj, g_ret, g_vol, g_sharpe = instance.evaluate_portfolio(greedy_bstr)
    g_ms = (time.perf_counter() - t0) * 1000.0
    greedy_baseline = {
        "objective_value": round(g_obj, 6),
        "expected_return": round(g_ret, 6),
        "portfolio_vol": round(g_vol, 6),
        "sharpe_proxy": round(g_sharpe, 6),
        "elapsed_ms": round(g_ms, 3),
    }

    # 3. Cardinality-preserving Simulated Annealing baseline
    t1 = time.perf_counter()
    sa_bits = [1 if ch == "1" else 0 for ch in greedy_bstr]
    curr_bstr = greedy_bstr
    curr_obj = g_obj
    best_sa_bstr = curr_bstr
    best_sa_obj = curr_obj
    sa_trace: list[float] = [curr_obj]

    sa_steps = 800
    for step in range(sa_steps):
        temp = max(0.002, 0.25 * ((0.01) ** (step / float(sa_steps))))
        ones = [i for i, b in enumerate(sa_bits) if b == 1]
        zeros = [i for i, b in enumerate(sa_bits) if b == 0]
        if not ones or not zeros:
            break
        out_idx = int(ones[int(rng.integers(0, len(ones)))])
        in_idx = int(zeros[int(rng.integers(0, len(zeros)))])
        sa_bits[out_idx] = 0
        sa_bits[in_idx] = 1
        cand_bstr = "".join("1" if b else "0" for b in sa_bits)
        cand_obj, _, _, _ = instance.evaluate_portfolio(cand_bstr)
        delta = cand_obj - curr_obj
        if delta <= 0.0 or float(rng.random()) < math.exp(-delta / temp):
            curr_obj = cand_obj
            curr_bstr = cand_bstr
            if curr_obj < best_sa_obj:
                best_sa_obj = curr_obj
                best_sa_bstr = curr_bstr
        else:
            sa_bits[out_idx] = 1
            sa_bits[in_idx] = 0
        sa_trace.append(curr_obj)

    _, sa_ret, sa_vol, sa_sharpe = instance.evaluate_portfolio(best_sa_bstr)
    sa_ms = (time.perf_counter() - t1) * 1000.0
    sa_baseline = {
        "best_objective": round(best_sa_obj, 6),
        "mean_objective": round(float(np.mean(sa_trace)), 6),
        "expected_return": round(sa_ret, 6),
        "portfolio_vol": round(sa_vol, 6),
        "sharpe_proxy": round(sa_sharpe, 6),
        "elapsed_ms": round(sa_ms, 3),
    }

    # 4. HiGHS edge-linearized MILP baseline
    t2 = time.perf_counter()
    edges = list(instance.native_edges)
    num_edges = len(edges)
    num_vars = n + num_edges

    c_vec = np.zeros(num_vars, dtype=np.float64)
    c_vec[:n] = -instance.expected_returns + instance.risk_aversion * (
        instance.asset_vols**2
    )
    for e_idx, edge in enumerate(edges):
        c_vec[n + e_idx] = 2.0 * instance.risk_aversion * instance.edge_covariances[edge]

    # Constraints:
    #   sum(x_i) == k
    #   For each edge e=(u,v):
    #     y_e - x_u <= 0
    #     y_e - x_v <= 0
    #     x_u + x_v - y_e <= 1
    num_rows = 1 + 3 * num_edges
    a_mat = np.zeros((num_rows, num_vars), dtype=np.float64)
    lb = np.full(num_rows, -np.inf, dtype=np.float64)
    ub = np.zeros(num_rows, dtype=np.float64)

    a_mat[0, :n] = 1.0
    lb[0] = float(k)
    ub[0] = float(k)

    for e_idx, (u, v) in enumerate(edges):
        r0 = 1 + 3 * e_idx
        a_mat[r0, n + e_idx] = 1.0
        a_mat[r0, u] = -1.0
        ub[r0] = 0.0

        a_mat[r0 + 1, n + e_idx] = 1.0
        a_mat[r0 + 1, v] = -1.0
        ub[r0 + 1] = 0.0

        a_mat[r0 + 2, u] = 1.0
        a_mat[r0 + 2, v] = 1.0
        a_mat[r0 + 2, n + e_idx] = -1.0
        ub[r0 + 2] = 1.0

    integrality = np.ones(num_vars, dtype=np.int8)
    milp_res = milp(
        c=c_vec,
        integrality=integrality,
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(a_mat, lb, ub),
        options={"time_limit": 2.0},
    )
    if milp_res.x is not None:
        milp_raw = "".join("1" if val > 0.5 else "0" for val in milp_res.x[:n])
        milp_bstr, _ = repair_bitstring_cardinality(milp_raw, instance)
    else:
        milp_bstr = greedy_bstr

    m_obj, m_ret, m_vol, m_sharpe = instance.evaluate_portfolio(milp_bstr)
    m_ms = (time.perf_counter() - t2) * 1000.0
    highs_baseline = {
        "objective_value": round(m_obj, 6),
        "expected_return": round(m_ret, 6),
        "portfolio_vol": round(m_vol, 6),
        "sharpe_proxy": round(m_sharpe, 6),
        "elapsed_ms": round(m_ms, 3),
    }

    return {
        "uniform_random": uniform_random,
        "greedy_return_to_vol": greedy_baseline,
        "simulated_annealing": sa_baseline,
        "highs_linearized_milp": highs_baseline,
    }


def build_offline_heron_backend(
    num_qubits: int,
    native_edges: tuple[tuple[int, int], ...],
    seed: int = 42,
    physical_layout: list[int] | None = None,
) -> Any:
    """Build an offline Qiskit GenericBackendV2 matching IBM Heron r2 ISA."""
    from qiskit.providers.fake_provider import GenericBackendV2

    layout = physical_layout if physical_layout is not None else list(range(int(num_qubits)))
    total_qubits = max(int(num_qubits), (max(layout) + 1) if layout else int(num_qubits))
    coupling_map: list[list[int]] = []
    for u, v in native_edges:
        pu, pv = int(layout[u]), int(layout[v])
        coupling_map.append([pu, pv])
        coupling_map.append([pv, pu])

    return GenericBackendV2(
        num_qubits=total_qubits,
        basis_gates=["cz", "id", "rz", "sx", "x"],
        coupling_map=coupling_map,
        seed=int(seed),
    )


def transpile_and_measure_circuit(
    qc: Any,
    backend: Any,
    physical_layout: list[int],
) -> tuple[Any, int, int]:
    """
    Transpile a circuit with `generate_preset_pass_manager(optimization_level=3)`
    and return `(transpiled_qc, transpiled_depth, transpiled_2q_gates)`.
    """
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    backend_nq = getattr(backend, "num_qubits", None)
    layout_to_use = list(physical_layout)
    if (
        isinstance(backend_nq, int)
        and layout_to_use
        and max(layout_to_use) >= backend_nq
    ):
        layout_to_use = list(range(int(qc.num_qubits)))

    pm = generate_preset_pass_manager(
        optimization_level=3,
        backend=backend,
        initial_layout=layout_to_use,
    )
    transpiled = pm.run(qc)
    depth = int(transpiled.depth()) if callable(getattr(transpiled, "depth", None)) else 0
    two_q_gates = sum(
        1 for inst in getattr(transpiled, "data", ()) if len(getattr(inst, "qubits", ())) == 2
    )
    return transpiled, depth, two_q_gates


def check_transpiled_depth_guardrail(
    transpiled_depth: int, max_depth: int = MAX_LIVE_TRANSPILED_DEPTH
) -> None:
    """Abort live QPU submission if transpiled depth exceeds SWAP-blowup threshold."""
    if int(transpiled_depth) > int(max_depth):
        raise RuntimeError(
            f"Live QPU submission aborted: transpiled_depth={transpiled_depth} "
            f"exceeds safety guardrail max_depth={max_depth}."
        )


def _synthesize_dry_run_preview_counts(
    instance: UtilityPortfolio100QInstance,
    bias_fields: dict[int, float] | None,
    lagrange_mu: float,
    seed: int,
    preview_samples: int = 128,
) -> dict[str, int]:
    """
    Synthesize lightweight local dry-run preview counts (0 QPU shots spent) in
    Qiskit little-endian order so the 2-iteration closed-loop bias-field pipeline
    can be exercised end-to-end offline.
    """
    rng = np.random.default_rng(seed)
    n = instance.num_assets
    lin_scores = (
        instance.expected_returns
        - instance.risk_aversion * (instance.asset_vols**2)
        - float(lagrange_mu)
    )
    counts: dict[str, int] = {}
    for _ in range(preview_samples):
        big_endian_bits: list[str] = []
        for i in range(n):
            b_val = float(bias_fields.get(i, 0.0)) if bias_fields else 0.0
            # bias > 0 tilts toward |0>, bias < 0 tilts toward |1>
            logit = 2.0 * float(lin_scores[i]) - 0.8 * b_val
            p_one = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, logit))))
            big_endian_bits.append("1" if float(rng.random()) < p_one else "0")
        le_key = "".join(big_endian_bits)[::-1]
        counts[le_key] = counts.get(le_key, 0) + 1
    return counts


def _summarize_iteration_counts(
    iteration: int,
    job_id: str,
    shots_recorded: int,
    transpiled_depth: int,
    transpiled_2q_gates: int,
    lagrange_mu: float,
    raw_le_counts: dict[str, int],
    instance: UtilityPortfolio100QInstance,
    elapsed_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate raw and repaired portfolio metrics and compute bias-field feedback."""
    feedback = compute_marginals_and_bias_update(
        counts=raw_le_counts,
        num_qubits=instance.num_assets,
        budget_k=instance.budget_k,
        current_mu=lagrange_mu,
        mu_step=0.025,
    )
    norm_counts: dict[str, int] = feedback["normalized_counts"]
    total_samples = max(int(feedback["total_shots"]), 1)

    raw_vals: list[tuple[float, int]] = []
    rep_vals: list[tuple[float, int]] = []
    raw_best_obj = float("inf")
    raw_sum = 0.0
    rep_best_obj = float("inf")
    rep_best_bstr = "0" * instance.num_assets
    rep_best_ret = 0.0
    rep_best_vol = 0.0
    rep_best_sharpe = 0.0
    rep_sum = 0.0
    hamming_sum = 0.0

    for bstr, cnt in norm_counts.items():
        r_obj, _, _, _ = instance.evaluate_portfolio(bstr)
        raw_vals.append((r_obj, cnt))
        raw_sum += r_obj * cnt
        if r_obj < raw_best_obj:
            raw_best_obj = r_obj

        rep_bstr, h_dist = repair_bitstring_cardinality(bstr, instance)
        p_obj, p_ret, p_vol, p_sharpe = instance.evaluate_portfolio(rep_bstr)
        rep_vals.append((p_obj, cnt))
        rep_sum += p_obj * cnt
        hamming_sum += float(h_dist) * cnt
        if p_obj < rep_best_obj:
            rep_best_obj = p_obj
            rep_best_bstr = rep_bstr
            rep_best_ret = p_ret
            rep_best_vol = p_vol
            rep_best_sharpe = p_sharpe

    iter_record = {
        "iteration": int(iteration),
        "job_id": str(job_id),
        "shots": int(shots_recorded),
        "transpiled_depth": int(transpiled_depth),
        "transpiled_2q_gates": int(transpiled_2q_gates),
        "lagrange_mu": round(float(lagrange_mu), 6),
        "raw_mean_cardinality": round(float(feedback["mean_k"]), 4),
        "raw_exact_k_rate_pct": round(float(feedback["exact_k_rate_pct"]), 4),
        "raw_best_objective": round(float(raw_best_obj), 6),
        "raw_mean_objective": round(float(raw_sum / total_samples), 6),
        "raw_cvar10_objective": round(_compute_weighted_cvar10(raw_vals), 6),
        "repaired_best_objective": round(float(rep_best_obj), 6),
        "repaired_mean_objective": round(float(rep_sum / total_samples), 6),
        "repaired_cvar10_objective": round(_compute_weighted_cvar10(rep_vals), 6),
        "repaired_best_bitstring": rep_best_bstr,
        "repaired_best_return": round(float(rep_best_ret), 6),
        "repaired_best_vol": round(float(rep_best_vol), 6),
        "repaired_best_sharpe": round(float(rep_best_sharpe), 6),
        "mean_repair_hamming": round(float(hamming_sum / total_samples), 4),
        "elapsed_s": round(float(elapsed_s), 4),
    }
    return iter_record, feedback


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "PravahaQ 100-Qubit Hardware-Native BF-DCQO Portfolio Utility Runner "
            "(defaults to --dry-run with 0 QPU shots)."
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
        "--num-assets",
        type=int,
        default=100,
        help="Number of portfolio assets / qubits (default: 100).",
    )
    parser.add_argument(
        "--budget-k",
        type=int,
        default=35,
        help="Target exact cardinality K (default: 35).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=2048,
        help="Shot budget per iteration for live runs (default: 2048).",
    )
    parser.add_argument(
        "--max-shots-cap",
        type=int,
        default=4096,
        help="Hard safety cap on QPU shots per submission (default: 4096).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="Number of closed-loop BF-DCQO iterations (default: 2, capped <= 3).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="Number of counterdiabatic impulse steps per circuit (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic generation seed (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Transpile and verify closed-loop pipeline with 0 QPU shots (default behavior).",
    )
    parser.add_argument(
        "--inspect-live-backend",
        action="store_true",
        help="In --dry-run mode, connect to live IBM backend coupling map & calibration (0 QPU shots).",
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
        help="Directory for saving deterministic JSON artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_if_available()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Strict dual-flag safety gate matching run_ibm_qpu_smoke.py
    if args.submit and not args.confirm_live_qpu:
        print(
            "[ERROR] Live QPU submission blocked: pass BOTH --submit AND "
            "--confirm-live-qpu to authorize spending real QPU shots.",
            file=sys.stderr,
        )
        return 2

    if args.shots <= 0 or args.shots > args.max_shots_cap:
        print(
            f"[ERROR] Invalid --shots={args.shots}: must satisfy "
            f"1 <= shots <= --max-shots-cap ({args.max_shots_cap}).",
            file=sys.stderr,
        )
        return 2

    if args.num_assets <= 0 or args.budget_k <= 0 or args.budget_k > args.num_assets:
        print(
            f"[ERROR] Invalid portfolio dimensions: num_assets={args.num_assets}, "
            f"budget_k={args.budget_k}.",
            file=sys.stderr,
        )
        return 2

    num_iterations = min(max(int(args.iterations), 1), MAX_ITERATIONS_CAP)
    if args.iterations > MAX_ITERATIONS_CAP:
        print(
            f"[WARN] --iterations={args.iterations} capped to {MAX_ITERATIONS_CAP}.",
            file=sys.stderr,
        )

    is_live_submit = bool(args.submit and args.confirm_live_qpu and not args.dry_run)
    backend_requested = (
        args.backend
        or os.getenv("IBM_TARGET_BACKEND", "").strip()
        or "least_busy"
    )

    session = IBMRuntimeHardwareSession(
        backend_name=backend_requested,
        shots=args.shots,
        allow_simulator_fallback=False,
        live_hardware=is_live_submit,
        channel=args.channel,
        instance=args.instance,
        max_shots_cap=args.max_shots_cap,
    )

    backend: Any
    resolved_backend_name = backend_requested
    is_fallback = False
    live_coupling_edges: list[tuple[int, int]] | None = None

    if is_live_submit or getattr(args, "inspect_live_backend", False):
        try:
            service = session._connect_service()
            backend = session._resolve_backend(service, min_num_qubits=args.num_assets)
            resolved_backend_name = (
                backend.name
                if isinstance(getattr(backend, "name", None), str)
                else backend_requested
            )
            cmap = getattr(backend, "coupling_map", None)
            if cmap is not None and hasattr(cmap, "get_edges"):
                live_coupling_edges = [(int(u), int(v)) for u, v in cmap.get_edges()]
        except (RuntimeError, ValueError) as exc:
            print(
                f"[ERROR] Failed to connect to IBM Quantum backend: "
                f"{redact_sensitive_text(str(exc))}",
                file=sys.stderr,
            )
            return 1

    instance = build_portfolio_instance(
        num_assets=args.num_assets,
        budget_k=args.budget_k,
        seed=args.seed,
        coupling_edges=live_coupling_edges,
    )

    if not (is_live_submit or getattr(args, "inspect_live_backend", False)):
        is_fallback = True
        backend = build_offline_heron_backend(
            num_qubits=instance.num_assets,
            native_edges=instance.native_edges,
            seed=args.seed,
            physical_layout=instance.physical_layout,
        )
        if resolved_backend_name in ("", "auto", "least_busy"):
            resolved_backend_name = "offline_heron_r2_heavy_hex"

    median_2q_error = _extract_median_2q_error(backend)
    if median_2q_error is None:
        median_2q_error = 0.0026

    # Closed-loop BF-DCQO iterations (iter 0 pure CD -> iter 1+ feedback)
    iterations_output: list[dict[str, Any]] = []
    bias_fields: dict[int, float] | None = None
    current_mu = float(instance.initial_lagrange_mu)

    for iter_idx in range(num_iterations):
        t_iter = time.perf_counter()
        h_terms, j_terms, k_terms = instance.build_ising_terms(lagrange_mu=current_mu)
        qc = build_hardware_native_100q_bfdcqo_circuit(
            num_qubits=instance.num_assets,
            h=h_terms,
            J=j_terms,
            K=k_terms,
            bias_fields=bias_fields,
            steps=args.steps,
            dt=0.25,
            alpha_scale=1.0,
        )
        transpiled_qc, transpiled_depth, transpiled_2q_gates = (
            transpile_and_measure_circuit(qc, backend, instance.physical_layout)
        )

        if is_live_submit:
            try:
                check_transpiled_depth_guardrail(
                    transpiled_depth, max_depth=MAX_LIVE_TRANSPILED_DEPTH
                )
            except RuntimeError as exc:
                print(
                    f"[ERROR] {redact_sensitive_text(str(exc))}",
                    file=sys.stderr,
                )
                return 3

            try:
                from qiskit_ibm_runtime import SamplerV2
            except ImportError as exc:
                print(
                    f"[ERROR] qiskit-ibm-runtime is required for live submission: "
                    f"{redact_sensitive_text(str(exc))}",
                    file=sys.stderr,
                )
                return 1

            sampler = SamplerV2(mode=backend)
            job = sampler.run([transpiled_qc], shots=args.shots)
            job_id = redact_sensitive_text(str(job.job_id()))
            pub_result = job.result()[0]
            raw_le_counts = _extract_sampler_counts(pub_result)
            shots_recorded = int(sum(raw_le_counts.values()))
        else:
            job_id = f"DRY_RUN_ITER_{iter_idx}"
            raw_le_counts = _synthesize_dry_run_preview_counts(
                instance=instance,
                bias_fields=bias_fields,
                lagrange_mu=current_mu,
                seed=args.seed + 37 * iter_idx,
            )
            shots_recorded = 0

        elapsed_s = time.perf_counter() - t_iter
        iter_record, feedback = _summarize_iteration_counts(
            iteration=iter_idx,
            job_id=job_id,
            shots_recorded=shots_recorded,
            transpiled_depth=transpiled_depth,
            transpiled_2q_gates=transpiled_2q_gates,
            lagrange_mu=current_mu,
            raw_le_counts=raw_le_counts,
            instance=instance,
            elapsed_s=elapsed_s,
        )
        iterations_output.append(iter_record)

        # Closed-loop update for the next iteration
        bias_fields = feedback["bias_fields"]
        current_mu = float(feedback["next_mu"])

    classical_baselines = compute_classical_baselines(
        instance, full_budget=bool(is_live_submit)
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "execution_mode": "HARDWARE" if is_live_submit else "DRY_RUN",
        "is_fallback": bool(is_fallback),
        "backend_name": redact_sensitive_text(str(resolved_backend_name)),
        "num_qubits": int(instance.num_assets),
        "budget_k": int(instance.budget_k),
        "seed": int(instance.seed),
        "hardware_metrics": {
            "median_2q_error": round(float(median_2q_error), 6),
            "physical_layout": list(instance.physical_layout),
            "native_edge_count": len(instance.native_edges),
            "native_triad_count": len(instance.native_triads),
        },
        "iterations": iterations_output,
        "classical_baselines": classical_baselines,
    }

    serialized = redact_sensitive_text(json.dumps(payload, indent=2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    mode_tag = "hardware" if is_live_submit else "dryrun"
    safe_backend = "".join(
        ch if ch.isalnum() or ch in ("_", "-") else "_"
        for ch in resolved_backend_name
    )
    out_file = args.output_dir / f"utility_100q_{safe_backend}_{mode_tag}_{ts_tag}.json"
    out_file.write_text(serialized + "\n", encoding="utf-8")

    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
