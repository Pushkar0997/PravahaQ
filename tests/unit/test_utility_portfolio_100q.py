"""Unit tests for the 100-asset sparse-factor + 3-body sector portfolio engine."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from pravaha_q.domain.utility_portfolio_100q import (
    MarketUniverse100,
    builtin_heron_r2_heavy_hex_edges,
    embed_portfolio_onto_heavy_hex,
    evaluate_full_covariance_portfolio,
    generate_100_asset_market_universe,
    load_market_universe_from_json,
    repair_cardinality_deterministic,
    run_classical_100q_baselines,
)


def _eval_ising_energy(
    bits: np.ndarray,
    constant_offset: float,
    ising_h: dict[int, float],
    ising_J: dict[tuple[int, int], float],
    ising_K: dict[tuple[int, int, int], float],
) -> float:
    """Evaluate H_C(z) with z_i = 1 - 2 * x_i."""
    z = 1.0 - 2.0 * bits.astype(np.float64)
    energy = float(constant_offset)
    for i, h_val in ising_h.items():
        energy += h_val * float(z[i])
    for (u, v), j_val in ising_J.items():
        energy += j_val * float(z[u] * z[v])
    for (u, v, w), k_val in ising_K.items():
        energy += k_val * float(z[u] * z[v] * z[w])
    return energy


def test_generate_100_asset_market_universe_properties() -> None:
    market = generate_100_asset_market_universe(
        num_assets=100, budget_k=35, num_sectors=10, risk_aversion=0.5, seed=42
    )
    assert isinstance(market, MarketUniverse100)
    assert market.num_assets == 100
    assert len(market.tickers) == 100
    assert len(set(market.tickers)) == 100
    assert len(market.sectors) == 100
    assert len(set(market.sectors)) == 10
    assert market.budget_k == 35
    assert market.risk_aversion == pytest.approx(0.5)

    # Annualized returns in [0.05, 0.24] and volatilities in [0.14, 0.42]
    assert np.all(market.expected_returns >= 0.05 - 1e-12)
    assert np.all(market.expected_returns <= 0.24 + 1e-12)
    vols = np.sqrt(np.diag(market.covariance_matrix))
    assert np.all(vols >= 0.14 - 1e-12)
    assert np.all(vols <= 0.42 + 1e-12)

    # Symmetric positive-semidefinite (strictly PD) full covariance
    cov = market.covariance_matrix
    assert cov.shape == (100, 100)
    assert np.allclose(cov, cov.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(cov)
    assert float(eigvals[0]) > 0.0

    # Intra-sector average correlation exceeds inter-sector average correlation
    corr = cov / np.outer(vols, vols)
    intra_corrs: list[float] = []
    inter_corrs: list[float] = []
    for i in range(100):
        for j in range(i + 1, 100):
            if market.sectors[i] == market.sectors[j]:
                intra_corrs.append(float(corr[i, j]))
            else:
                inter_corrs.append(float(corr[i, j]))
    assert float(np.mean(intra_corrs)) > float(np.mean(inter_corrs)) + 0.15

    # Intra-sector 3-body cubic penalties T_{ijk} > 0
    assert len(market.cubic_sector_triads) >= 30
    for (i, j, k), weight in market.cubic_sector_triads.items():
        assert 0 <= i < j < k < 100
        assert weight > 0.0
        assert market.sectors[i] == market.sectors[j] == market.sectors[k]

    # Deterministic reproducibility
    market_repeat = generate_100_asset_market_universe(
        num_assets=100, budget_k=35, num_sectors=10, risk_aversion=0.5, seed=42
    )
    assert market.tickers == market_repeat.tickers
    assert np.array_equal(market.expected_returns, market_repeat.expected_returns)
    assert np.array_equal(market.covariance_matrix, market_repeat.covariance_matrix)
    assert market.cubic_sector_triads == market_repeat.cubic_sector_triads


def test_load_market_universe_from_json_roundtrip(tmp_path: Path) -> None:
    market = generate_100_asset_market_universe(num_assets=12, budget_k=4, num_sectors=3, seed=7)
    json_path = tmp_path / "viniyoq_universe.json"
    payload = {
        "tickers": list(market.tickers),
        "sectors": list(market.sectors),
        "expected_returns": market.expected_returns.tolist(),
        "covariance_matrix": market.covariance_matrix.tolist(),
        "budget_k": market.budget_k,
        "risk_aversion": market.risk_aversion,
        "cubic_sector_triads": {
            f"{i},{j},{k}": w for (i, j, k), w in market.cubic_sector_triads.items()
        },
        "metadata": {"source": "ViniyoQ-test"},
    }
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_market_universe_from_json(json_path)
    assert loaded.tickers == market.tickers
    assert loaded.sectors == market.sectors
    assert loaded.budget_k == market.budget_k
    assert np.allclose(loaded.expected_returns, market.expected_returns, atol=1e-12)
    assert np.allclose(loaded.covariance_matrix, market.covariance_matrix, atol=1e-12)
    assert loaded.cubic_sector_triads == market.cubic_sector_triads
    assert loaded.metadata["source"] == "ViniyoQ-test"

    # Non-PSD covariance must be rejected
    bad_cov = np.eye(4)
    bad_cov[0, 1] = bad_cov[1, 0] = 2.0
    bad_path = tmp_path / "bad_cov.json"
    bad_path.write_text(
        json.dumps(
            {
                "tickers": ["A", "B", "C", "D"],
                "sectors": ["S0", "S0", "S1", "S1"],
                "expected_returns": [0.1, 0.1, 0.1, 0.1],
                "covariance_matrix": bad_cov.tolist(),
                "budget_k": 2,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="positive semidefinite"):
        load_market_universe_from_json(bad_path)


def test_builtin_heron_r2_heavy_hex_edges_structure() -> None:
    edges = builtin_heron_r2_heavy_hex_edges()
    adj: dict[int, set[int]] = {}
    for u, v in edges:
        assert u < v
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    # Exactly 156 qubits (0..155)
    assert len(adj) == 156
    assert min(adj) == 0
    assert max(adj) == 155

    # Max degree 3, contains both degree-2 and degree-3 nodes
    degrees = [len(nbrs) for nbrs in adj.values()]
    assert max(degrees) == 3
    assert any(d == 2 for d in degrees)
    assert any(d == 3 for d in degrees)

    # Single connected component
    visited: set[int] = set()
    stack = [0]
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            stack.extend(adj[node] - visited)
    assert len(visited) == 156

    # True heavy-hex lattice has zero triangles
    for u, v in edges:
        assert adj[u].isdisjoint(adj[v])


def test_embed_portfolio_100q_zero_non_native_edges_and_coverage() -> None:
    market = generate_100_asset_market_universe(num_assets=100, budget_k=35, num_sectors=10, seed=42)
    emb = embed_portfolio_onto_heavy_hex(market)

    expected_keys = {
        "physical_layout",
        "native_edges",
        "native_triads",
        "ising_h",
        "ising_J",
        "ising_K",
        "constant_offset",
        "lagrange_mu",
        "edge_covariance_coverage_pct",
    }
    assert expected_keys.issubset(emb.keys())

    layout = emb["physical_layout"]
    assert len(layout) == 100
    assert len(set(layout)) == 100

    # Verify every edge in native_edges maps to a real physical Heron r2 edge
    phys_edge_set = set(builtin_heron_r2_heavy_hex_edges())
    native_edge_set = set(emb["native_edges"])
    for u, v in native_edge_set:
        assert 0 <= u < v < 100
        p_u, p_v = layout[u], layout[v]
        assert (min(p_u, p_v), max(p_u, p_v)) in phys_edge_set

    # STRICT: Zero non-native edges in ising_J
    assert len(emb["ising_J"]) > 0
    for edge in emb["ising_J"]:
        assert edge in native_edge_set

    # Native Y-star triads must have center natively connected to both leaves
    assert len(emb["native_triads"]) > 0
    assert len(emb["ising_K"]) == len(emb["native_triads"])
    for c_node, n1, n2 in emb["native_triads"]:
        assert (min(c_node, n1), max(c_node, n1)) in native_edge_set
        assert (min(c_node, n2), max(c_node, n2)) in native_edge_set
        assert tuple(sorted((c_node, n1, n2))) in emb["ising_K"]

    # Topology-aware placement captures more covariance than uniform edge density (|E| / C(100,2))
    uniform_edge_share_pct = 100.0 * len(native_edge_set) / (100 * 99 / 2)
    assert emb["edge_covariance_coverage_pct"] > uniform_edge_share_pct * 1.25


def test_exact_hubo_to_ising_equivalence_on_12q_slice() -> None:
    """Verify exact HUBO-to-Ising algebraic equivalence (<= 1e-10) on an N=12 slice."""
    market_12 = generate_100_asset_market_universe(
        num_assets=12, budget_k=4, num_sectors=3, risk_aversion=0.5, seed=19
    )

    # Case A: Complete 12-qubit coupling graph (all 3-body triad pairs are native edges)
    complete_edges = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    emb_full = embed_portfolio_onto_heavy_hex(market_12, coupling_edges=complete_edges)
    lam = emb_full["lagrange_mu"]
    assert set(emb_full["ising_J"]).issubset(set(emb_full["native_edges"]))

    rng = np.random.default_rng(123)
    test_vectors = rng.integers(0, 2, size=(128, 12), dtype=np.int8)
    for x in test_vectors:
        ev = evaluate_full_covariance_portfolio(x, market_12)
        hubo_energy = ev["objective_value"] + lam * float(np.sum(x))
        ising_energy = _eval_ising_energy(
            x,
            emb_full["constant_offset"],
            emb_full["ising_h"],
            emb_full["ising_J"],
            emb_full["ising_K"],
        )
        assert abs(ising_energy - hubo_energy) <= 1e-10

    # Case B: Heavy-hex 12-qubit slice (zero non-native edges in ising_J + exact native HUBO match)
    emb_hh = embed_portfolio_onto_heavy_hex(market_12)
    native_edge_set = set(emb_hh["native_edges"])
    assert set(emb_hh["ising_J"]).issubset(native_edge_set)

    lam_hh = emb_hh["lagrange_mu"]
    mu = market_12.expected_returns
    cov = market_12.covariance_matrix
    gamma = market_12.risk_aversion
    triad_weights = market_12.cubic_sector_triads

    for x in test_vectors:
        xf = x.astype(np.float64)
        # Sparse native HUBO on native_edges + hardware-native projected Y-star triads
        sparse_hubo = float(np.sum((-mu + gamma * np.diag(cov) + lam_hh) * xf))
        for u, v in emb_hh["native_edges"]:
            sparse_hubo += 2.0 * gamma * float(cov[u, v]) * float(xf[u] * xf[v])
        for c_node, n1, n2 in emb_hh["native_triads"]:
            t_w = triad_weights[tuple(sorted((c_node, n1, n2)))]
            # Exact binary equivalent of native Y-star projection (zero non-native leaf Z_n1 Z_n2)
            z_n1 = 1.0 - 2.0 * float(xf[n1])
            z_n2 = 1.0 - 2.0 * float(xf[n2])
            leaf_pair = (min(n1, n2), max(n1, n2))
            leaf_correction = 0.0 if leaf_pair in native_edge_set else 0.125 * t_w * z_n1 * z_n2
            sparse_hubo += t_w * float(xf[c_node] * xf[n1] * xf[n2]) - leaf_correction

        ising_energy = _eval_ising_energy(
            x,
            emb_hh["constant_offset"],
            emb_hh["ising_h"],
            emb_hh["ising_J"],
            emb_hh["ising_K"],
        )
        assert abs(ising_energy - sparse_hubo) <= 1e-10


def test_evaluate_full_covariance_portfolio_exactness() -> None:
    market = generate_100_asset_market_universe(num_assets=10, budget_k=4, num_sectors=2, seed=5)
    bitstring = "1110010000"
    res = evaluate_full_covariance_portfolio(bitstring, market)

    x = np.array([int(c) for c in bitstring], dtype=np.float64)
    exp_ret = float(market.expected_returns @ x)
    var = float(x @ market.covariance_matrix @ x)
    vol = float(np.sqrt(var))
    cubic = sum(
        w for (i, j, k), w in market.cubic_sector_triads.items() if x[i] and x[j] and x[k]
    )
    obj = -exp_ret + market.risk_aversion * var + cubic

    assert res["bitstring"] == bitstring
    assert res["selected_count"] == 4
    assert res["budget_k"] == 4
    assert res["is_exact_cardinality"] is True
    assert res["is_within_budget"] is True
    assert res["expected_return"] == pytest.approx(exp_ret, abs=1e-12)
    assert res["portfolio_variance"] == pytest.approx(var, abs=1e-12)
    assert res["portfolio_vol"] == pytest.approx(vol, abs=1e-12)
    assert res["sharpe_proxy"] == pytest.approx(exp_ret / max(vol, 1e-9), abs=1e-12)
    assert res["cubic_penalty"] == pytest.approx(cubic, abs=1e-12)
    assert res["objective_value"] == pytest.approx(obj, abs=1e-12)


def test_repair_cardinality_deterministic_all_inputs() -> None:
    market = generate_100_asset_market_universe(num_assets=100, budget_k=35, num_sectors=10, seed=42)
    rng = np.random.default_rng(99)

    edge_cases = [
        "0" * 100,
        "1" * 100,
        "1" * 35 + "0" * 65,
        "0" * 90 + "1" * 10,
        "1" * 80 + "0" * 20,
    ]
    random_cases = [
        "".join(str(int(b)) for b in rng.integers(0, 2, size=100)) for _ in range(40)
    ]

    for bits in edge_cases + random_cases:
        rep_no_polish = repair_cardinality_deterministic(bits, market, polish_swaps=0)
        rep_polished = repair_cardinality_deterministic(bits, market, polish_swaps=20)
        rep_polished_repeat = repair_cardinality_deterministic(bits, market, polish_swaps=20)

        assert rep_no_polish["is_exact_cardinality"] is True
        assert rep_no_polish["selected_count"] == 35
        assert rep_polished["is_exact_cardinality"] is True
        assert rep_polished["selected_count"] == 35
        assert rep_polished["is_within_budget"] is True

        # Strictly deterministic
        assert rep_polished["bitstring"] == rep_polished_repeat["bitstring"]
        assert rep_polished["objective_value"] == rep_polished_repeat["objective_value"]

        # Polish never worsens objective
        assert rep_polished["objective_value"] <= rep_no_polish["objective_value"] + 1e-12

        # Exact hamming distance
        expected_hd = sum(a != b for a, b in zip(bits, rep_polished["bitstring"], strict=True))
        assert rep_polished["hamming_distance"] == expected_hd


def test_run_classical_100q_baselines_fast_and_honest() -> None:
    market = generate_100_asset_market_universe(num_assets=100, budget_k=35, num_sectors=10, seed=42)

    t0 = time.perf_counter()
    res = run_classical_100q_baselines(
        market,
        num_random_samples=2048,
        sa_restarts=12,
        sa_steps=6000,
        seed=42,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 5.0, f"Classical baselines took {elapsed_s:.2f}s (must be < 5.0s)"

    assert set(res.keys()) == {
        "uniform_random",
        "greedy_return_to_vol",
        "simulated_annealing",
        "highs_linearized_milp",
    }

    ur = res["uniform_random"]
    gr = res["greedy_return_to_vol"]
    sa = res["simulated_annealing"]
    milp_ref = res["highs_linearized_milp"]

    assert ur["best_evaluation"]["is_exact_cardinality"] is True
    assert ur["repaired_best_objective"] <= ur["repaired_cvar_10_objective"] <= ur["repaired_mean_objective"]
    assert gr["polished_evaluation"]["is_exact_cardinality"] is True
    assert gr["polished_evaluation"]["objective_value"] <= gr["raw_evaluation"]["objective_value"] + 1e-12

    assert sa["best_evaluation"]["is_exact_cardinality"] is True
    assert sa["best_objective"] <= sa["mean_objective"] + 1e-12
    assert sa["best_objective"] < ur["repaired_mean_objective"]
    assert sa["elapsed_ms"] > 0.0

    assert milp_ref["label"] == "linearized_diagonal_risk_milp_reference"
    assert milp_ref["raw_evaluation"]["is_exact_cardinality"] is True
    assert milp_ref["polished_evaluation"]["is_exact_cardinality"] is True
    assert (
        milp_ref["polished_evaluation"]["objective_value"]
        <= milp_ref["raw_evaluation"]["objective_value"] + 1e-12
    )
