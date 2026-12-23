"""
100-Asset Sparse-Factor + 3-Body Sector Portfolio Optimization Engine
=====================================================================
Multi-repo (PravahaQ + ViniyoQ + PramitiQ) utility-scale portfolio optimization
problem generator, IBM Heron r2 156-qubit heavy-hex topology embedder, exact
O(N^2) full-covariance + 3-body cubic evaluator, deterministic cardinality
repair with 1-swap polish, and anti-strawman classical baselines.

Hardware-native embedding compiles the sparse 3-body Ising Hamiltonian:
    H_C = C_0 * I + sum_i h_i Z_i
          + sum_{(u,v) in E_native} J_{uv} Z_u Z_v
          + sum_{(u,v,w) in T_native} K_{uvw} Z_u Z_v Z_w
using x_i = (1 - Z_i) / 2 and a 1-body Lagrange multiplier lagrange_mu * sum_i x_i
so there are ZERO all-to-all 2Q SWAP terms and ZERO non-native edges in J.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

_DEFAULT_SECTOR_NAMES: tuple[str, ...] = (
    "TECH",
    "FIN",
    "HLTH",
    "CONS",
    "IND",
    "ENER",
    "MAT",
    "UTIL",
    "COMM",
    "REAL",
)


@dataclass
class MarketUniverse100:
    """Typed container for an N-asset factor + 3-body sector portfolio instance."""

    tickers: tuple[str, ...]
    sectors: tuple[str, ...]
    expected_returns: np.ndarray
    covariance_matrix: np.ndarray
    budget_k: int
    risk_aversion: float
    cubic_sector_triads: dict[tuple[int, int, int], float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tickers = tuple(str(t) for t in self.tickers)
        self.sectors = tuple(str(s) for s in self.sectors)
        self.expected_returns = np.asarray(self.expected_returns, dtype=np.float64)
        self.covariance_matrix = np.asarray(self.covariance_matrix, dtype=np.float64)
        self.budget_k = int(self.budget_k)
        self.risk_aversion = float(self.risk_aversion)

        n = len(self.tickers)
        if n < 2:
            raise ValueError(f"MarketUniverse100 requires at least 2 assets, got {n}.")
        if len(self.sectors) != n:
            raise ValueError(
                f"sectors length ({len(self.sectors)}) must match tickers length ({n})."
            )
        if self.expected_returns.shape != (n,):
            raise ValueError(
                f"expected_returns must have shape ({n},), got {self.expected_returns.shape}."
            )
        if self.covariance_matrix.shape != (n, n):
            raise ValueError(
                f"covariance_matrix must have shape ({n}, {n}), got {self.covariance_matrix.shape}."
            )
        if not np.all(np.isfinite(self.expected_returns)) or not np.all(
            np.isfinite(self.covariance_matrix)
        ):
            raise ValueError("expected_returns and covariance_matrix must contain finite values.")
        if not np.allclose(self.covariance_matrix, self.covariance_matrix.T, atol=1e-8):
            raise ValueError("covariance_matrix must be symmetric.")
        if not (1 <= self.budget_k <= n):
            raise ValueError(f"budget_k must be in [1, {n}], got {self.budget_k}.")
        if self.risk_aversion < 0.0:
            raise ValueError(f"risk_aversion must be non-negative, got {self.risk_aversion}.")

        normalized_triads: dict[tuple[int, int, int], float] = {}
        for triad, weight in self.cubic_sector_triads.items():
            if len(triad) != 3:
                raise ValueError(f"Cubic triad must have 3 indices, got {triad}.")
            i, j, k = sorted((int(triad[0]), int(triad[1]), int(triad[2])))
            if len({i, j, k}) != 3 or not (0 <= i < j < k < n):
                raise ValueError(f"Invalid cubic triad indices {triad} for N={n}.")
            w = float(weight)
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(
                    f"Cubic triad weight for {triad} must be finite and > 0, got {weight}."
                )
            normalized_triads[(i, j, k)] = normalized_triads.get((i, j, k), 0.0) + w
        self.cubic_sector_triads = normalized_triads

    @property
    def num_assets(self) -> int:
        return len(self.tickers)


def generate_100_asset_market_universe(
    num_assets: int = 100,
    budget_k: int = 35,
    num_sectors: int = 10,
    risk_aversion: float = 0.5,
    seed: int = 42,
) -> MarketUniverse100:
    """
    Generate a realistic N-asset multi-sector factor covariance portfolio universe
    with annualized returns in [0.05, 0.24], annualized volatilities in [0.14, 0.42],
    symmetric positive-definite full covariance (market + sector + idiosyncratic),
    and intra-sector 3-body cubic crash-concentration penalties T_{ijk} > 0.
    """
    n = int(num_assets)
    k_budget = int(budget_k)
    s_count = int(num_sectors)
    if n < 3:
        raise ValueError(f"num_assets must be >= 3, got {n}.")
    if not (1 <= k_budget <= n):
        raise ValueError(f"budget_k must be in [1, {n}], got {k_budget}.")
    if not (1 <= s_count <= n):
        raise ValueError(f"num_sectors must be in [1, {n}], got {s_count}.")
    if risk_aversion < 0.0:
        raise ValueError(f"risk_aversion must be non-negative, got {risk_aversion}.")

    rng = np.random.default_rng(seed)

    sector_labels = [
        _DEFAULT_SECTOR_NAMES[s] if s < len(_DEFAULT_SECTOR_NAMES) else f"SEC{s:02d}"
        for s in range(s_count)
    ]

    # Contiguous sector blocks so assets in the same sector have nearby indices
    sector_ids = np.array([(i * s_count) // n for i in range(n)], dtype=np.int64)
    sector_local_counts: dict[int, int] = {}
    tickers_list: list[str] = []
    sectors_list: list[str] = []
    sector_members: dict[int, list[int]] = {s: [] for s in range(s_count)}

    for i in range(n):
        s_idx = int(sector_ids[i])
        local_idx = sector_local_counts.get(s_idx, 0)
        sector_local_counts[s_idx] = local_idx + 1
        tickers_list.append(f"S{s_idx:02d}_A{local_idx}")
        sectors_list.append(sector_labels[s_idx])
        sector_members[s_idx].append(i)

    # Annualized volatilities strictly in [0.14, 0.42]
    volatilities = rng.uniform(0.14, 0.42, size=n)

    # Construct strictly PD correlation matrix: market factor + sector factors + idiosyncratic
    beta_market = rng.uniform(0.35, 0.62, size=n)
    beta_sector = rng.uniform(0.40, 0.62, size=n)

    # Cap total systematic variance share <= 0.84 so idiosyncratic variance >= 0.16 (strictly PD)
    sys_var = beta_market**2 + beta_sector**2
    scale = np.where(sys_var > 0.84, np.sqrt(0.84 / sys_var), 1.0)
    beta_market = beta_market * scale
    beta_sector = beta_sector * scale
    idio_var = 1.0 - (beta_market**2 + beta_sector**2)

    factor_loadings = np.zeros((n, 1 + s_count), dtype=np.float64)
    factor_loadings[:, 0] = beta_market
    for i in range(n):
        factor_loadings[i, 1 + int(sector_ids[i])] = beta_sector[i]

    corr = factor_loadings @ factor_loadings.T + np.diag(idio_var)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    cov = np.outer(volatilities, volatilities) * corr
    cov = 0.5 * (cov + cov.T)

    # Annualized expected returns in [0.05, 0.24] with realistic risk-return + alpha spread
    sector_premia = rng.uniform(-0.015, 0.025, size=s_count)
    raw_returns = (
        0.045
        + 0.34 * volatilities
        + np.array([sector_premia[int(s)] for s in sector_ids], dtype=np.float64)
        + rng.normal(0.0, 0.028, size=n)
    )
    expected_returns = np.clip(raw_returns, 0.05, 0.24)

    # Intra-sector 3-body cubic crash-concentration penalties T_{ijk} > 0
    cubic_triads: dict[tuple[int, int, int], float] = {}
    for s_idx in range(s_count):
        members = sector_members[s_idx]
        m = len(members)
        if m < 3:
            continue
        # Disjoint intra-sector triads
        for start in range(0, m - 2, 3):
            triad = (members[start], members[start + 1], members[start + 2])
            cubic_triads[triad] = round(float(rng.uniform(0.015, 0.045)), 6)
        # Additional tail-concentration bridge triad for larger sectors
        if m >= 6:
            bridge = (members[0], members[m // 2], members[m - 1])
            if bridge not in cubic_triads:
                cubic_triads[bridge] = round(float(rng.uniform(0.020, 0.050)), 6)

    min_eig = float(np.linalg.eigvalsh(cov)[0])
    return MarketUniverse100(
        tickers=tuple(tickers_list),
        sectors=tuple(sectors_list),
        expected_returns=expected_returns,
        covariance_matrix=cov,
        budget_k=k_budget,
        risk_aversion=float(risk_aversion),
        cubic_sector_triads=cubic_triads,
        metadata={
            "generator": "generate_100_asset_market_universe",
            "num_assets": n,
            "num_sectors": s_count,
            "seed": int(seed),
            "min_covariance_eigenvalue": min_eig,
            "num_cubic_triads": len(cubic_triads),
        },
    )


def load_market_universe_from_json(path: Path | str) -> MarketUniverse100:
    """
    Load a real or synthetic market universe JSON file (e.g., S&P-100 / Nifty-100
    exported by ViniyoQ) into a validated `MarketUniverse100` instance.

    Expected JSON keys:
      - tickers: list[str]
      - sectors: list[str]
      - expected_returns: list[float]
      - covariance_matrix: list[list[float]]
      - budget_k: int
      - risk_aversion: float (optional, default 0.5)
      - cubic_sector_triads: dict["i,j,k", float] or list[[i, j, k, weight]] (optional)
      - metadata: dict[str, Any] (optional)
    """
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"Market universe JSON file not found: {src_path}")

    payload = json.loads(src_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Market universe JSON root must be an object.")

    required = ("tickers", "sectors", "expected_returns", "covariance_matrix", "budget_k")
    for req in required:
        if req not in payload:
            raise ValueError(f"Market universe JSON missing required field '{req}'.")

    cov = np.asarray(payload["covariance_matrix"], dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"covariance_matrix must be square 2D, got shape {cov.shape}.")
    if not np.allclose(cov, cov.T, atol=1e-6):
        raise ValueError("covariance_matrix in JSON is not symmetric within 1e-6.")
    cov = 0.5 * (cov + cov.T)

    min_eig = float(np.linalg.eigvalsh(cov)[0])
    if min_eig < -1e-7:
        raise ValueError(
            f"covariance_matrix in JSON is not positive semidefinite (min eigenvalue={min_eig:.3e})."
        )

    raw_triads = payload.get("cubic_sector_triads", {})
    triads: dict[tuple[int, int, int], float] = {}
    if isinstance(raw_triads, dict):
        for key, val in raw_triads.items():
            parts = [p.strip() for p in str(key).split(",") if p.strip() != ""]
            if len(parts) != 3:
                raise ValueError(f"Expected 'i,j,k' triad key, got {key!r}.")
            i, j, k = sorted((int(parts[0]), int(parts[1]), int(parts[2])))
            triads[(i, j, k)] = float(val)
    elif isinstance(raw_triads, list):
        for entry in raw_triads:
            if not isinstance(entry, list) or len(entry) != 4:
                raise ValueError(f"Expected [i, j, k, weight] triad entry, got {entry!r}.")
            i, j, k = sorted((int(entry[0]), int(entry[1]), int(entry[2])))
            triads[(i, j, k)] = float(entry[3])
    else:
        raise ValueError("'cubic_sector_triads' must be a dict or list of [i, j, k, weight].")

    metadata = dict(payload.get("metadata", {}))
    metadata.setdefault("source_file", src_path.name)
    metadata["min_covariance_eigenvalue"] = min_eig

    return MarketUniverse100(
        tickers=tuple(str(t) for t in payload["tickers"]),
        sectors=tuple(str(s) for s in payload["sectors"]),
        expected_returns=np.asarray(payload["expected_returns"], dtype=np.float64),
        covariance_matrix=cov,
        budget_k=int(payload["budget_k"]),
        risk_aversion=float(payload.get("risk_aversion", 0.5)),
        cubic_sector_triads=triads,
        metadata=metadata,
    )


def builtin_heron_r2_heavy_hex_edges() -> list[tuple[int, int]]:
    """
    Return the deterministic 156-qubit IBM Heron r2 heavy-hex adjacency list
    (matching ibm_fez / ibm_marrakesh / ibm_kingston 8x16 horizontal rows +
    7x4 staggered vertical bridge rows = 156 qubits, max degree 3, zero triangles).
    """
    edges: list[tuple[int, int]] = []
    num_horiz_rows = 8
    row_len = 16

    # Horizontal rows: row r uses qubits [r*20 .. r*20 + 15]
    for r in range(num_horiz_rows):
        base = r * 20
        for c in range(row_len - 1):
            edges.append((base + c, base + c + 1))

    # Bridge rows: bridge row b (0..6) uses qubits [b*20 + 16 .. b*20 + 19]
    # Even bridge rows connect columns (3, 7, 11, 15); odd connect columns (1, 5, 9, 13)
    for b in range(num_horiz_rows - 1):
        bridge_base = b * 20 + 16
        top_base = b * 20
        bot_base = (b + 1) * 20
        cols = (3, 7, 11, 15) if (b % 2 == 0) else (1, 5, 9, 13)
        for idx, col in enumerate(cols):
            bridge_q = bridge_base + idx
            edges.append((top_base + col, bridge_q))
            edges.append((bridge_q, bot_base + col))

    normalized = sorted({(min(u, v), max(u, v)) for u, v in edges})
    return normalized


def _build_adjacency(edges: Sequence[tuple[int, int]]) -> dict[int, list[int]]:
    adj: dict[int, set[int]] = {}
    for u_raw, v_raw in edges:
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    return {node: sorted(nbrs) for node, nbrs in adj.items()}


def _select_connected_subgraph(
    adj: dict[int, list[int]],
    num_qubits: int,
) -> list[int]:
    """Select a connected N-qubit physical subgraph via BFS from a central degree-3 node."""
    if len(adj) < num_qubits:
        raise ValueError(
            f"Coupling graph has only {len(adj)} nodes, fewer than required N={num_qubits}."
        )

    # Find connected components and select largest
    visited_global: set[int] = set()
    components: list[list[int]] = []
    for node in sorted(adj):
        if node in visited_global:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([node])
        visited_global.add(node)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nbr in adj[cur]:
                if nbr not in visited_global:
                    visited_global.add(nbr)
                    queue.append(nbr)
        components.append(sorted(comp))

    largest_comp = max(components, key=lambda c: (len(c), -c[0]))
    if len(largest_comp) < num_qubits:
        raise ValueError(
            f"Largest connected component has {len(largest_comp)} nodes, fewer than N={num_qubits}."
        )

    # Pick central degree-3 node (or highest-degree central node if graph has no degree-3 nodes)
    deg3_nodes = [u for u in largest_comp if len(adj[u]) >= 3]
    candidates = deg3_nodes if deg3_nodes else largest_comp
    median_id = largest_comp[len(largest_comp) // 2]
    root = min(candidates, key=lambda u: (abs(u - median_id), -len(adj[u]), u))

    # Compact BFS expansion from root
    selected: list[int] = [root]
    selected_set: set[int] = {root}
    frontier: deque[int] = deque([root])
    while len(selected) < num_qubits and frontier:
        cur = frontier.popleft()
        # Prefer higher-degree neighbors first to capture more Y-stars
        nbrs = sorted(adj[cur], key=lambda nb: (-len(adj[nb]), nb))
        for nbr in nbrs:
            if nbr not in selected_set:
                selected.append(nbr)
                selected_set.add(nbr)
                frontier.append(nbr)
                if len(selected) == num_qubits:
                    break

    return selected


def embed_portfolio_onto_heavy_hex(
    market: MarketUniverse100,
    coupling_edges: list[tuple[int, int]] | None = None,
    lagrange_mu: float | None = None,
) -> dict[str, Any]:
    """
    Embed a MarketUniverse100 portfolio onto a connected N-qubit physical subgraph
    of a heavy-hex (or custom) coupling map and compile the hardware-native sparse
    3-body Ising Hamiltonian using x_i = (1 - Z_i) / 2 and a 1-body Lagrange
    cardinality multiplier lagrange_mu * sum_i x_i (ZERO all-to-all SWAP terms).
    """
    n = market.num_assets
    edges_source = (
        builtin_heron_r2_heavy_hex_edges() if coupling_edges is None else list(coupling_edges)
    )
    full_adj = _build_adjacency(edges_source)
    subgraph_nodes = _select_connected_subgraph(full_adj, n)
    subgraph_set = set(subgraph_nodes)

    sub_adj: dict[int, list[int]] = {
        p: [nb for nb in full_adj[p] if nb in subgraph_set] for p in subgraph_nodes
    }

    # Build sector grouping and intra-sector triads for topology-aware placement
    sectors_ordered: list[str] = []
    sector_to_assets: dict[str, list[int]] = {}
    for i, sec in enumerate(market.sectors):
        if sec not in sector_to_assets:
            sectors_ordered.append(sec)
            sector_to_assets[sec] = []
        sector_to_assets[sec].append(i)

    # Identify candidate physical Y-stars (center with degree >= 2 in subgraph)
    y_star_centers = sorted(
        [p for p in subgraph_nodes if len(sub_adj[p]) >= 3],
        key=lambda p: (-len(sub_adj[p]), p),
    )

    asset_to_phys: dict[int, int] = {}
    phys_to_asset: dict[int, int] = {}
    unplaced_phys: set[int] = set(subgraph_nodes)

    # Step 1: Place intra-sector cubic triads directly onto degree-3 Y-stars
    for triad in sorted(market.cubic_sector_triads):
        a, b, c = triad
        if a in asset_to_phys or b in asset_to_phys or c in asset_to_phys:
            continue
        placed_triad = False
        for p_center in y_star_centers:
            if p_center not in unplaced_phys:
                continue
            free_nbrs = [nb for nb in sub_adj[p_center] if nb in unplaced_phys]
            if len(free_nbrs) >= 2:
                p_n1, p_n2 = free_nbrs[0], free_nbrs[1]
                # Put the asset with highest total covariance with the other two at the center
                cov = market.covariance_matrix
                pair_scores = [
                    (abs(cov[a, b]) + abs(cov[a, c]), a, b, c),
                    (abs(cov[b, a]) + abs(cov[b, c]), b, a, c),
                    (abs(cov[c, a]) + abs(cov[c, b]), c, a, b),
                ]
                _, center_asset, leaf1, leaf2 = max(pair_scores, key=lambda t: (t[0], -t[1]))
                for asset_idx, phys_q in (
                    (center_asset, p_center),
                    (leaf1, p_n1),
                    (leaf2, p_n2),
                ):
                    asset_to_phys[asset_idx] = phys_q
                    phys_to_asset[phys_q] = asset_idx
                    unplaced_phys.remove(phys_q)
                placed_triad = True
                break
        if not placed_triad:
            continue

    # Step 2: Place remaining assets sector-by-sector to maximize native intra-sector covariance
    cov = market.covariance_matrix
    for sec in sectors_ordered:
        remaining_in_sec = [a for a in sector_to_assets[sec] if a not in asset_to_phys]
        # Order assets in sector by descending total intra-sector covariance
        remaining_in_sec.sort(
            key=lambda a: (
                -float(sum(abs(cov[a, other]) for other in sector_to_assets[sec] if other != a)),
                a,
            )
        )
        for asset_idx in remaining_in_sec:
            if not unplaced_phys:
                break
            # Score each unplaced physical qubit by covariance with already-placed neighbors
            best_phys: int | None = None
            best_key: tuple[float, int, int] = (-1.0, -1, 0)
            for p in sorted(unplaced_phys):
                cov_gain = 0.0
                same_sec_nbrs = 0
                placed_nbrs = 0
                for nb in sub_adj[p]:
                    if nb in phys_to_asset:
                        placed_nbrs += 1
                        other_asset = phys_to_asset[nb]
                        cov_gain += abs(float(cov[asset_idx, other_asset]))
                        if market.sectors[other_asset] == sec:
                            same_sec_nbrs += 1
                score_key = (cov_gain, same_sec_nbrs, placed_nbrs)
                if best_phys is None or score_key > best_key:
                    best_phys = p
                    best_key = score_key
            assert best_phys is not None
            asset_to_phys[asset_idx] = best_phys
            phys_to_asset[best_phys] = asset_idx
            unplaced_phys.remove(best_phys)

    physical_layout = [asset_to_phys[i] for i in range(n)]

    # Logical native edges (u < v) corresponding to direct physical edges
    native_edge_set: set[tuple[int, int]] = set()
    logical_adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for p_u in subgraph_nodes:
        l_u = phys_to_asset[p_u]
        for p_v in sub_adj[p_u]:
            l_v = phys_to_asset[p_v]
            if l_u < l_v:
                native_edge_set.add((l_u, l_v))
                logical_adj[l_u].add(l_v)
                logical_adj[l_v].add(l_u)
    native_edges = sorted(native_edge_set)

    # Identify native Y-star triads (center, nbr1, nbr2) matching market.cubic_sector_triads
    native_triads: list[tuple[int, int, int]] = []
    native_triad_weights: list[tuple[tuple[int, int, int], float]] = []
    for (i, j, k), weight in sorted(market.cubic_sector_triads.items()):
        # Check if any node in {i, j, k} is natively adjacent to both others
        center: int | None = None
        leaves: tuple[int, int] | None = None
        if j in logical_adj[i] and k in logical_adj[i]:
            center, leaves = i, (j, k)
        elif i in logical_adj[j] and k in logical_adj[j]:
            center, leaves = j, (i, k)
        elif i in logical_adj[k] and j in logical_adj[k]:
            center, leaves = k, (i, j)
        if center is not None and leaves is not None:
            triad_oriented = (center, min(leaves), max(leaves))
            native_triads.append(triad_oriented)
            native_triad_weights.append((triad_oriented, float(weight)))

    # Auto-calibrate 1-body Lagrange multiplier if not provided
    mu = market.expected_returns
    gamma = market.risk_aversion
    if lagrange_mu is None:
        occ = float(market.budget_k) / float(n)
        marginal_linear = np.empty(n, dtype=np.float64)
        for i in range(n):
            nbr_quad = sum(2.0 * gamma * float(cov[i, j]) for j in logical_adj[i])
            marginal_linear[i] = -float(mu[i]) + gamma * float(cov[i, i]) + occ * nbr_quad
        for (c_node, n1, n2), t_val in native_triad_weights:
            contrib = (occ * occ) * t_val
            marginal_linear[c_node] += contrib
            marginal_linear[n1] += contrib
            marginal_linear[n2] += contrib
        sorted_m = np.sort(marginal_linear)
        if market.budget_k < n:
            calibrated_mu = -0.5 * float(sorted_m[market.budget_k - 1] + sorted_m[market.budget_k])
        else:
            calibrated_mu = -float(sorted_m[-1]) - 0.1
    else:
        calibrated_mu = float(lagrange_mu)

    # Compile hardware-native sparse 3-body Ising Hamiltonian via x_i = (1 - Z_i) / 2
    constant_offset = 0.0
    ising_h: dict[int, float] = {}
    ising_J: dict[tuple[int, int], float] = {}
    ising_K: dict[tuple[int, int, int], float] = {}

    # 1. Linear terms: (-mu_i + gamma * Sigma_ii + lagrange_mu) * (1 - Z_i) / 2
    for i in range(n):
        l_coeff = -float(mu[i]) + gamma * float(cov[i, i]) + calibrated_mu
        constant_offset += 0.5 * l_coeff
        ising_h[i] = ising_h.get(i, 0.0) - 0.5 * l_coeff

    # 2. Native 2-body covariance terms: (2 * gamma * Sigma_uv) * (1 - Z_u)(1 - Z_v) / 4
    for u, v in native_edges:
        q_coeff = 2.0 * gamma * float(cov[u, v])
        if abs(q_coeff) <= 1e-15:
            continue
        q4 = 0.25 * q_coeff
        constant_offset += q4
        ising_h[u] = ising_h.get(u, 0.0) - q4
        ising_h[v] = ising_h.get(v, 0.0) - q4
        ising_J[(u, v)] = ising_J.get((u, v), 0.0) + q4

    # 3. Native 3-body Y-star triad terms: T * (1 - Z_c)(1 - Z_a)(1 - Z_b) / 8
    # Keep strictly native edges in ising_J (zero non-native 2Q terms on heavy-hex).
    for (c_node, n1, n2), t_val in native_triad_weights:
        w8 = 0.125 * t_val
        constant_offset += w8
        ising_h[c_node] = ising_h.get(c_node, 0.0) - w8
        ising_h[n1] = ising_h.get(n1, 0.0) - w8
        ising_h[n2] = ising_h.get(n2, 0.0) - w8
        for pair in (
            (min(c_node, n1), max(c_node, n1)),
            (min(c_node, n2), max(c_node, n2)),
            (min(n1, n2), max(n1, n2)),
        ):
            if pair in native_edge_set:
                ising_J[pair] = ising_J.get(pair, 0.0) + w8
        triad_key = tuple(sorted((c_node, n1, n2)))
        ising_K[(triad_key[0], triad_key[1], triad_key[2])] = (
            ising_K.get((triad_key[0], triad_key[1], triad_key[2]), 0.0) - w8
        )

    # Prune numerical noise
    ising_h_clean = {idx: val for idx, val in sorted(ising_h.items()) if abs(val) > 1e-12}
    ising_J_clean = {pair: val for pair, val in sorted(ising_J.items()) if abs(val) > 1e-12}
    ising_K_clean = {triad: val for triad, val in sorted(ising_K.items()) if abs(val) > 1e-12}

    # Edge covariance coverage percentage (share of total |off-diagonal covariance| on native edges)
    triu_i, triu_j = np.triu_indices(n, k=1)
    total_abs_offdiag = float(np.sum(np.abs(cov[triu_i, triu_j])))
    native_abs_offdiag = float(sum(abs(float(cov[u, v])) for u, v in native_edges))
    edge_cov_coverage_pct = (
        (100.0 * native_abs_offdiag / total_abs_offdiag) if total_abs_offdiag > 1e-15 else 0.0
    )

    return {
        "physical_layout": physical_layout,
        "native_edges": native_edges,
        "native_triads": native_triads,
        "ising_h": ising_h_clean,
        "ising_J": ising_J_clean,
        "ising_K": ising_K_clean,
        "constant_offset": float(constant_offset),
        "lagrange_mu": float(calibrated_mu),
        "edge_covariance_coverage_pct": float(edge_cov_coverage_pct),
    }


def _parse_bitstring_array(bitstring: str | Sequence[int] | np.ndarray, n: int) -> np.ndarray:
    if isinstance(bitstring, str):
        cleaned = bitstring.strip()
        if len(cleaned) != n:
            raise ValueError(f"Expected bitstring of length {n}, got {len(cleaned)}.")
        if any(ch not in ("0", "1") for ch in cleaned):
            raise ValueError(f"Bitstring must contain only '0' and '1', got {bitstring!r}.")
        return np.fromiter((1 if ch == "1" else 0 for ch in cleaned), dtype=np.int8, count=n)
    arr = np.asarray(bitstring, dtype=np.int8)
    if arr.ndim != 1 or arr.size != n:
        raise ValueError(f"Expected binary vector of length {n}, got shape {arr.shape}.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("Binary vector entries must be 0 or 1.")
    return arr.copy()


def _array_to_bitstring(x: np.ndarray) -> str:
    return "".join("1" if int(b) == 1 else "0" for b in x)


def _build_triad_adjacency(
    num_assets: int,
    cubic_sector_triads: dict[tuple[int, int, int], float],
) -> list[list[tuple[int, int, float]]]:
    adj: list[list[tuple[int, int, float]]] = [[] for _ in range(num_assets)]
    for (i, j, k), weight in cubic_sector_triads.items():
        w = float(weight)
        adj[i].append((j, k, w))
        adj[j].append((i, k, w))
        adj[k].append((i, j, w))
    return adj


def evaluate_full_covariance_portfolio(
    bitstring: str | Sequence[int] | np.ndarray,
    market: MarketUniverse100,
) -> dict[str, Any]:
    """
    Exact O(N^2) vectorized evaluation against the FULL dense covariance_matrix
    and ALL cubic_sector_triads. Lower objective_value is better:
        objective_value = -mu^T x + risk_aversion * x^T Sigma x + cubic_penalty
    """
    n = market.num_assets
    x_int = _parse_bitstring_array(bitstring, n)
    x = x_int.astype(np.float64)

    selected_count = int(np.sum(x_int))
    expected_return = float(market.expected_returns @ x)
    portfolio_variance = max(0.0, float(x @ market.covariance_matrix @ x))
    portfolio_vol = float(math.sqrt(portfolio_variance))
    sharpe_proxy = float(expected_return / max(portfolio_vol, 1e-9))

    cubic_penalty = 0.0
    for (i, j, k), weight in market.cubic_sector_triads.items():
        if x_int[i] and x_int[j] and x_int[k]:
            cubic_penalty += float(weight)

    objective_value = (
        -expected_return + market.risk_aversion * portfolio_variance + cubic_penalty
    )

    return {
        "bitstring": _array_to_bitstring(x_int),
        "selected_count": selected_count,
        "budget_k": market.budget_k,
        "is_exact_cardinality": selected_count == market.budget_k,
        "is_within_budget": selected_count <= market.budget_k,
        "expected_return": expected_return,
        "portfolio_variance": portfolio_variance,
        "portfolio_vol": portfolio_vol,
        "sharpe_proxy": sharpe_proxy,
        "cubic_penalty": cubic_penalty,
        "objective_value": float(objective_value),
    }


def _repair_array_in_place(
    x_orig: np.ndarray,
    market: MarketUniverse100,
    triad_adj: list[list[tuple[int, int, float]]],
    polish_swaps: int,
) -> np.ndarray:
    """Fast exact incremental deterministic cardinality repair + 1-for-1 swap polish."""
    x = x_orig.copy()
    n = market.num_assets
    k_target = market.budget_k
    mu = market.expected_returns
    cov = market.covariance_matrix
    diag_cov = np.diag(cov)
    gamma = market.risk_aversion

    s = cov @ x.astype(np.float64)
    count = int(np.sum(x))

    # Drop worst-marginal assets while count > budget_k
    while count > k_target:
        selected_idx = np.flatnonzero(x == 1)
        deltas = mu[selected_idx] + gamma * (-2.0 * s[selected_idx] + diag_cov[selected_idx])
        if market.cubic_sector_triads:
            for pos, idx in enumerate(selected_idx):
                c_delta = 0.0
                for a, b, w in triad_adj[int(idx)]:
                    if x[a] and x[b]:
                        c_delta -= w
                deltas[pos] += c_delta
        best_pos = int(np.argmin(deltas))
        drop_idx = int(selected_idx[best_pos])
        x[drop_idx] = 0
        s -= cov[:, drop_idx]
        count -= 1

    # Add best-marginal assets while count < budget_k
    while count < k_target:
        unselected_idx = np.flatnonzero(x == 0)
        deltas = -mu[unselected_idx] + gamma * (2.0 * s[unselected_idx] + diag_cov[unselected_idx])
        if market.cubic_sector_triads:
            for pos, idx in enumerate(unselected_idx):
                c_delta = 0.0
                for a, b, w in triad_adj[int(idx)]:
                    if x[a] and x[b]:
                        c_delta += w
                deltas[pos] += c_delta
        best_pos = int(np.argmin(deltas))
        add_idx = int(unselected_idx[best_pos])
        x[add_idx] = 1
        s += cov[:, add_idx]
        count += 1

    # Up to polish_swaps deterministic improving 1-for-1 swaps
    if polish_swaps > 0 and 0 < k_target < n:
        has_triads = bool(market.cubic_sector_triads)
        for _ in range(int(polish_swaps)):
            sel = np.flatnonzero(x == 1)
            unsel = np.flatnonzero(x == 0)

            # Vectorized exact quadratic + linear delta matrix of shape (K, N-K)
            drop_lin_quad = mu[sel] + gamma * (-2.0 * s[sel] + diag_cov[sel])
            add_lin_quad = -mu[unsel] + gamma * (2.0 * s[unsel] + diag_cov[unsel])
            delta_mat = (
                drop_lin_quad[:, None]
                + add_lin_quad[None, :]
                - (2.0 * gamma) * cov[np.ix_(sel, unsel)]
            )

            if has_triads:
                # Drop cubic delta per selected asset
                drop_cubic = np.zeros(sel.size, dtype=np.float64)
                for p_i, i_idx in enumerate(sel):
                    for a, b, w in triad_adj[int(i_idx)]:
                        if x[a] and x[b]:
                            drop_cubic[p_i] -= w
                delta_mat += drop_cubic[:, None]

                # Add cubic delta per unselected asset (excluding triads containing dropped i)
                add_cubic_base = np.zeros(unsel.size, dtype=np.float64)
                sel_pos_map = {int(i_idx): p_i for p_i, i_idx in enumerate(sel)}
                for p_j, j_idx in enumerate(unsel):
                    for a, b, w in triad_adj[int(j_idx)]:
                        if x[a] and x[b]:
                            add_cubic_base[p_j] += w
                            # If a or b is the dropped asset i, this triad won't activate after swap
                            if a in sel_pos_map:
                                delta_mat[sel_pos_map[a], p_j] -= w
                            if b in sel_pos_map:
                                delta_mat[sel_pos_map[b], p_j] -= w
                delta_mat += add_cubic_base[None, :]

            flat_best = int(np.argmin(delta_mat))
            best_delta = float(delta_mat.flat[flat_best])
            if best_delta >= -1e-12:
                break
            p_i, p_j = divmod(flat_best, unsel.size)
            i_drop = int(sel[p_i])
            j_add = int(unsel[p_j])
            x[i_drop] = 0
            x[j_add] = 1
            s += cov[:, j_add] - cov[:, i_drop]

    return x


def repair_cardinality_deterministic(
    bitstring: str | Sequence[int] | np.ndarray,
    market: MarketUniverse100,
    polish_swaps: int = 20,
) -> dict[str, Any]:
    """
    Deterministically repair ANY N-bitstring to exact cardinality sum(x) == budget_k
    by iteratively dropping the worst-marginal asset (if > budget_k) or adding the
    best-marginal asset (if < budget_k) under the exact full-covariance + cubic
    objective, followed by up to `polish_swaps` improving 1-for-1 swaps.
    """
    if polish_swaps < 0:
        raise ValueError(f"polish_swaps must be >= 0, got {polish_swaps}.")
    x_orig = _parse_bitstring_array(bitstring, market.num_assets)
    triad_adj = _build_triad_adjacency(market.num_assets, market.cubic_sector_triads)
    x_repaired = _repair_array_in_place(x_orig, market, triad_adj, polish_swaps=int(polish_swaps))
    hamming_distance = int(np.sum(x_orig != x_repaired))
    result = evaluate_full_covariance_portfolio(x_repaired, market)
    result["hamming_distance"] = hamming_distance
    return result


def _cvar_best_10pct(values: np.ndarray) -> float:
    """Mean of the best (lowest) 10% objective values."""
    sorted_vals = np.sort(values)
    k = max(1, int(math.ceil(0.10 * sorted_vals.size)))
    return float(np.mean(sorted_vals[:k]))


def run_classical_100q_baselines(
    market: MarketUniverse100,
    *,
    num_random_samples: int = 2048,
    sa_restarts: int = 12,
    sa_steps: int = 6000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Run 4 honest anti-strawman classical baselines on the EXACT full-covariance +
    3-body cubic objective:
      (a) uniform_random (raw + cardinality-repaired mean/best/CVaR-10%),
      (b) greedy_return_to_vol (exact K by mu_i / sqrt(Sigma_ii) + 1-swap polish),
      (c) simulated_annealing (multi-restart exact-K swap SA),
      (d) highs_linearized_milp (scipy.optimize.milp linear + diagonal-risk reference
          evaluated on full covariance + repaired polish).
    """
    if num_random_samples < 1:
        raise ValueError(f"num_random_samples must be >= 1, got {num_random_samples}.")
    if sa_restarts < 1:
        raise ValueError(f"sa_restarts must be >= 1, got {sa_restarts}.")
    if sa_steps < 1:
        raise ValueError(f"sa_steps must be >= 1, got {sa_steps}.")

    n = market.num_assets
    k_target = market.budget_k
    mu = market.expected_returns
    cov = market.covariance_matrix
    diag_cov = np.diag(cov)
    gamma = market.risk_aversion
    triad_adj = _build_triad_adjacency(n, market.cubic_sector_triads)
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # (a) Uniform Random Baseline (raw + cardinality-repaired)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    samples = rng.integers(0, 2, size=(num_random_samples, n), dtype=np.int8)
    samples_f = samples.astype(np.float64)
    raw_returns = samples_f @ mu
    raw_vars = np.sum((samples_f @ cov) * samples_f, axis=1)
    raw_cubic = np.zeros(num_random_samples, dtype=np.float64)
    for (i, j, k), w in market.cubic_sector_triads.items():
        raw_cubic += w * (samples[:, i] & samples[:, j] & samples[:, k])
    raw_objs = -raw_returns + gamma * raw_vars + raw_cubic
    raw_exact_rate = float(np.mean(np.sum(samples, axis=1) == k_target))

    repaired_samples = np.empty_like(samples)
    for m_idx in range(num_random_samples):
        repaired_samples[m_idx] = _repair_array_in_place(
            samples[m_idx], market, triad_adj, polish_swaps=0
        )
    rep_f = repaired_samples.astype(np.float64)
    rep_returns = rep_f @ mu
    rep_vars = np.sum((rep_f @ cov) * rep_f, axis=1)
    rep_cubic = np.zeros(num_random_samples, dtype=np.float64)
    for (i, j, k), w in market.cubic_sector_triads.items():
        rep_cubic += w * (repaired_samples[:, i] & repaired_samples[:, j] & repaired_samples[:, k])
    rep_objs = -rep_returns + gamma * rep_vars + rep_cubic

    best_raw_idx = int(np.argmin(raw_objs))
    best_rep_idx = int(np.argmin(rep_objs))
    best_rep_eval = evaluate_full_covariance_portfolio(repaired_samples[best_rep_idx], market)
    uniform_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    uniform_random_result = {
        "num_samples": int(num_random_samples),
        "raw_mean_objective": float(np.mean(raw_objs)),
        "raw_best_objective": float(raw_objs[best_raw_idx]),
        "raw_cvar_10_objective": _cvar_best_10pct(raw_objs),
        "raw_exact_cardinality_rate": raw_exact_rate,
        "repaired_mean_objective": float(np.mean(rep_objs)),
        "repaired_best_objective": float(best_rep_eval["objective_value"]),
        "repaired_cvar_10_objective": _cvar_best_10pct(rep_objs),
        "best_bitstring": best_rep_eval["bitstring"],
        "best_evaluation": best_rep_eval,
        "elapsed_ms": float(uniform_elapsed_ms),
    }

    # ------------------------------------------------------------------
    # (b) Greedy Return-to-Vol Baseline + 1-Swap Polish
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    vols = np.sqrt(np.maximum(diag_cov, 1e-18))
    ratios = mu / vols
    order = sorted(range(n), key=lambda idx: (-float(ratios[idx]), idx))
    greedy_x = np.zeros(n, dtype=np.int8)
    for idx in order[:k_target]:
        greedy_x[idx] = 1
    greedy_raw_eval = evaluate_full_covariance_portfolio(greedy_x, market)
    greedy_polished_eval = repair_cardinality_deterministic(greedy_x, market, polish_swaps=50)
    greedy_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    greedy_result = {
        "raw_evaluation": greedy_raw_eval,
        "polished_evaluation": greedy_polished_eval,
        "best_objective": float(greedy_polished_eval["objective_value"]),
        "best_bitstring": greedy_polished_eval["bitstring"],
        "elapsed_ms": float(greedy_elapsed_ms),
    }

    # ------------------------------------------------------------------
    # (c) Multi-Restart Exact-K Swap Simulated Annealing
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    restart_objs: list[float] = []
    global_best_obj = float("inf")
    global_best_x = greedy_x.copy()
    has_triads = bool(market.cubic_sector_triads)
    t_start = 0.25
    t_end = 1e-4
    cool_ratio = t_end / t_start

    for _ in range(sa_restarts):
        perm = rng.permutation(n)
        x = np.zeros(n, dtype=np.int8)
        sel = [int(v) for v in perm[:k_target]]
        unsel = [int(v) for v in perm[k_target:]]
        x[sel] = 1
        s = cov @ x.astype(np.float64)

        cur_obj = float(evaluate_full_covariance_portfolio(x, market)["objective_value"])
        best_r_obj = cur_obj
        best_r_x = x.copy()

        if 0 < k_target < n:
            n_sel = len(sel)
            n_unsel = len(unsel)
            sel_picks = rng.integers(0, n_sel, size=sa_steps)
            unsel_picks = rng.integers(0, n_unsel, size=sa_steps)
            u_rand = rng.random(size=sa_steps)
            inv_steps = 1.0 / max(sa_steps - 1, 1)

            for step in range(sa_steps):
                pi = int(sel_picks[step])
                pj = int(unsel_picks[step])
                i_idx = sel[pi]
                j_idx = unsel[pj]

                delta = (
                    float(mu[i_idx] - mu[j_idx])
                    + gamma
                    * (
                        2.0 * float(s[j_idx] - s[i_idx])
                        + float(diag_cov[i_idx] + diag_cov[j_idx] - 2.0 * cov[i_idx, j_idx])
                    )
                )
                if has_triads:
                    for a, b, w in triad_adj[i_idx]:
                        if x[a] and x[b]:
                            delta -= w
                    for a, b, w in triad_adj[j_idx]:
                        if a != i_idx and b != i_idx and x[a] and x[b]:
                            delta += w

                accept = delta <= 0.0
                if not accept:
                    temp = t_start * (cool_ratio ** (step * inv_steps))
                    if u_rand[step] < math.exp(-delta / max(temp, 1e-12)):
                        accept = True

                if accept:
                    x[i_idx] = 0
                    x[j_idx] = 1
                    sel[pi] = j_idx
                    unsel[pj] = i_idx
                    s += cov[:, j_idx] - cov[:, i_idx]
                    cur_obj += delta
                    if cur_obj < best_r_obj:
                        best_r_obj = cur_obj
                        best_r_x = x.copy()

        # Re-evaluate exact full objective to avoid any cumulative drift
        exact_r_eval = evaluate_full_covariance_portfolio(best_r_x, market)
        exact_r_obj = float(exact_r_eval["objective_value"])
        restart_objs.append(exact_r_obj)
        if exact_r_obj < global_best_obj:
            global_best_obj = exact_r_obj
            global_best_x = best_r_x

    sa_best_eval = evaluate_full_covariance_portfolio(global_best_x, market)
    sa_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    sa_result = {
        "restarts": int(sa_restarts),
        "steps_per_restart": int(sa_steps),
        "best_objective": float(sa_best_eval["objective_value"]),
        "mean_objective": float(np.mean(restart_objs)),
        "std_objective": float(np.std(restart_objs)),
        "best_bitstring": sa_best_eval["bitstring"],
        "best_evaluation": sa_best_eval,
        "elapsed_ms": float(sa_elapsed_ms),
    }

    # ------------------------------------------------------------------
    # (d) HiGHS Linearized MILP Reference (Linear + Diagonal-Risk)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    c_linear = -mu + gamma * diag_cov
    constraints = LinearConstraint(np.ones((1, n), dtype=np.float64), float(k_target), float(k_target))
    integrality = np.ones(n, dtype=np.int8)
    bounds: Bounds = Bounds(np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64))

    milp_res = milp(
        c=c_linear,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
    )
    if not milp_res.success or milp_res.x is None:
        raise RuntimeError(f"HiGHS linearized MILP failed: {milp_res.message}")

    milp_x = np.rint(milp_res.x).astype(np.int8)
    milp_raw_eval = evaluate_full_covariance_portfolio(milp_x, market)
    milp_polished_eval = repair_cardinality_deterministic(milp_x, market, polish_swaps=50)
    milp_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    milp_result = {
        "label": "linearized_diagonal_risk_milp_reference",
        "solver": "scipy.optimize.milp (HiGHS)",
        "solver_status": int(milp_res.status),
        "linearized_objective": float(milp_res.fun),
        "raw_evaluation": milp_raw_eval,
        "polished_evaluation": milp_polished_eval,
        "best_objective": float(milp_polished_eval["objective_value"]),
        "best_bitstring": milp_polished_eval["bitstring"],
        "elapsed_ms": float(milp_elapsed_ms),
    }

    return {
        "uniform_random": uniform_random_result,
        "greedy_return_to_vol": greedy_result,
        "simulated_annealing": sa_result,
        "highs_linearized_milp": milp_result,
    }
