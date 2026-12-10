"""
Domain-Agnostic QUBO & 3-Body HUBO Problem Builders
===================================================
Provides typed, domain-independent constructors and evaluators that compile
directly into PravahaQ's canonical `HUBOPolynomial` (and from there into
`IsingSpinGlass`, `BF-DCQO`, `MultistagePCE`, `IQO-BnB`, `MPS`, IBM, and IQM):

  1. Portfolio Optimization (`build_portfolio_hubo` + `evaluate_portfolio_bitstring`):
     Markowitz mean-variance objective + Montanez-Barrera slack-free unbalanced
     budget inequality (`sum x_i <= budget_k`, zero slack qubits) + optional
     3-body cubic sector/skewness concentration triads `T_{ijk} x_i x_j x_k`.
  2. Weighted Max-Cut (`build_maxcut_hubo` + `evaluate_maxcut_bitstring`).
  3. Portable JSON HUBO Loader (`load_hubo_from_json`) with strict schema and
     index bounds validation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pravaha_q.domain.exceptions import HUBOCompilationError
from pravaha_q.math_engine.hubo_builder import HUBOPolynomial
from pravaha_q.math_engine.unbalanced_penalties import (
    InequalityConstraintSpec,
    compile_unbalanced_inequality_penalty,
)


@dataclass(frozen=True)
class GenericHUBOInstance:
    """Domain-agnostic container bundling a compiled HUBOPolynomial and metadata."""

    name: str
    domain: str
    hubo: HUBOPolynomial
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PortfolioEvaluation:
    """Exact classical evaluation of a binary portfolio selection bitstring."""

    bitstring: str
    selected_assets: tuple[int, ...]
    selected_count: int
    budget_k: int
    is_valid: bool
    expected_return: float
    portfolio_variance: float
    cubic_penalty_value: float
    objective_value: float


def _parse_binary_vector(bitstring: str | Sequence[int], expected_len: int) -> list[int]:
    if isinstance(bitstring, str):
        cleaned = bitstring.strip()
        if any(ch not in ("0", "1") for ch in cleaned):
            raise ValueError(f"Bitstring must contain only '0' and '1', got {bitstring!r}.")
        bits = [int(ch) for ch in cleaned]
    else:
        bits = [int(v) for v in bitstring]
        if any(v not in (0, 1) for v in bits):
            raise ValueError("Binary vector entries must be 0 or 1.")
    if len(bits) != expected_len:
        raise ValueError(
            f"Expected bitstring of length {expected_len}, got {len(bits)}."
        )
    return bits


def build_portfolio_hubo(
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    budget_k: int,
    *,
    risk_aversion: float = 0.5,
    penalty_lambda1: float = 2.0,
    penalty_lambda2: float = 4.0,
    cubic_sector_triads: dict[tuple[int, int, int], float] | None = None,
    name: str = "Portfolio-HUBO",
) -> GenericHUBOInstance:
    """
    Build a Markowitz Portfolio Optimization HUBO with slack-free unbalanced
    budget constraint (`sum_i x_i <= budget_k`) and optional 3-body cubic
    sector/skewness concentration penalties:

        E(x) = -sum_i mu_i x_i
               + risk_aversion * sum_{i,j} Sigma_{ij} x_i x_j
               + sum_{i<j<k} T_{ijk} x_i x_j x_k
               + Phi_unbal(budget_k - sum_i x_i)
    """
    mu = np.asarray(expected_returns, dtype=np.float64)
    cov = np.asarray(covariance_matrix, dtype=np.float64)

    if mu.ndim != 1 or mu.size < 2:
        raise ValueError("expected_returns must be a 1D sequence with at least 2 assets.")
    n = int(mu.size)
    if cov.shape != (n, n):
        raise ValueError(
            f"covariance_matrix must have shape ({n}, {n}), got {cov.shape}."
        )
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(cov)):
        raise ValueError("expected_returns and covariance_matrix must contain finite values.")
    if not (1 <= int(budget_k) <= n):
        raise ValueError(f"budget_k must be in [1, {n}], got {budget_k}.")
    if risk_aversion < 0.0:
        raise ValueError(f"risk_aversion must be non-negative, got {risk_aversion}.")

    hubo = HUBOPolynomial(
        num_variables=n,
        variable_labels=[f"asset_{i}" for i in range(n)],
    )

    # Markowitz objective: -mu^T x + risk_aversion * x^T Sigma x
    for i in range(n):
        hubo.add_linear(i, float(-mu[i] + risk_aversion * cov[i, i]))
        for j in range(i + 1, n):
            pair_risk = float(risk_aversion * (cov[i, j] + cov[j, i]))
            if abs(pair_risk) > 1e-15:
                hubo.add_quadratic(i, j, pair_risk)

    # Slack-free Montanez-Barrera unbalanced budget penalty: budget_k - sum_i x_i >= 0
    budget_spec = InequalityConstraintSpec(
        name="portfolio_budget_cap",
        var_indices=tuple(range(n)),
        weights=tuple(1.0 for _ in range(n)),
        capacity=float(budget_k),
    )
    offset, lin_pen, quad_pen = compile_unbalanced_inequality_penalty(
        budget_spec,
        lambda1=float(penalty_lambda1),
        lambda2=float(penalty_lambda2),
    )
    hubo.add_constant(offset)
    for i, coeff in lin_pen.items():
        hubo.add_linear(i, coeff)
    for (i, j), coeff in quad_pen.items():
        hubo.add_quadratic(i, j, coeff)

    # Optional 3-body cubic sector/skewness concentration penalties
    cubic_count = 0
    if cubic_sector_triads:
        for triad, weight in cubic_sector_triads.items():
            if len(triad) != 3:
                raise HUBOCompilationError(
                    f"Cubic sector triad must have 3 indices, got {triad}."
                )
            i, j, k = int(triad[0]), int(triad[1]), int(triad[2])
            if len({i, j, k}) != 3:
                raise HUBOCompilationError(
                    f"Cubic sector triad indices must be distinct, got {triad}."
                )
            hubo.add_cubic(i, j, k, float(weight))
            cubic_count += 1

    return GenericHUBOInstance(
        name=name,
        domain="portfolio",
        hubo=hubo,
        metadata={
            "num_assets": n,
            "budget_k": int(budget_k),
            "risk_aversion": float(risk_aversion),
            "penalty_lambda1": float(penalty_lambda1),
            "penalty_lambda2": float(penalty_lambda2),
            "num_cubic_triads": cubic_count,
            "slack_qubits_added": 0,
        },
    )


def evaluate_portfolio_bitstring(
    bitstring: str | Sequence[int],
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    budget_k: int,
    *,
    risk_aversion: float = 0.5,
    cubic_sector_triads: dict[tuple[int, int, int], float] | None = None,
) -> PortfolioEvaluation:
    """Evaluate exact Markowitz return, risk, cubic triad cost, and budget validity."""
    mu = np.asarray(expected_returns, dtype=np.float64)
    cov = np.asarray(covariance_matrix, dtype=np.float64)
    n = int(mu.size)
    bits = _parse_binary_vector(bitstring, n)
    x = np.asarray(bits, dtype=np.float64)

    selected = tuple(i for i, b in enumerate(bits) if b == 1)
    exp_ret = float(mu @ x)
    variance = float(x @ cov @ x)

    cubic_val = 0.0
    if cubic_sector_triads:
        for (i, j, k), weight in cubic_sector_triads.items():
            if bits[i] and bits[j] and bits[k]:
                cubic_val += float(weight)

    obj = -exp_ret + float(risk_aversion) * variance + cubic_val
    return PortfolioEvaluation(
        bitstring="".join(str(b) for b in bits),
        selected_assets=selected,
        selected_count=len(selected),
        budget_k=int(budget_k),
        is_valid=len(selected) <= int(budget_k),
        expected_return=round(exp_ret, 6),
        portfolio_variance=round(variance, 6),
        cubic_penalty_value=round(cubic_val, 6),
        objective_value=round(obj, 6),
    )


def generate_sample_portfolio(
    num_assets: int = 6,
    budget_k: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int, dict[tuple[int, int, int], float]]:
    """Generate a deterministic positive-definite portfolio instance with 3-body sector triads."""
    if num_assets < 3:
        raise ValueError(f"num_assets must be >= 3, got {num_assets}.")
    clamped_budget = max(1, min(int(budget_k), num_assets))
    rng = np.random.default_rng(seed)
    expected_returns = np.round(rng.uniform(0.06, 0.24, size=num_assets), 4)
    factor = rng.normal(0.0, 0.12, size=(num_assets, max(2, num_assets // 2)))
    cov = factor @ factor.T + np.diag(rng.uniform(0.02, 0.08, size=num_assets))
    cov = np.round(0.5 * (cov + cov.T), 5)

    triads: dict[tuple[int, int, int], float] = {}
    for start in range(0, num_assets - 2, 3):
        triads[(start, start + 1, start + 2)] = 0.18
    return expected_returns, cov, clamped_budget, triads


def build_maxcut_hubo(
    num_nodes: int,
    edges: Sequence[tuple[int, int, float]] | Sequence[tuple[int, int]],
    *,
    name: str = "MaxCut-HUBO",
) -> GenericHUBOInstance:
    """
    Build a weighted Max-Cut minimization QUBO/HUBO:
        E(x) = -sum_{(u,v,w)} w * (x_u + x_v - 2 x_u x_v)
    so minimizing E(x) maximizes the cut weight sum_{(u,v,w): x_u != x_v} w.
    """
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}.")

    hubo = HUBOPolynomial(
        num_variables=int(num_nodes),
        variable_labels=[f"v_{i}" for i in range(num_nodes)],
    )
    normalized_edges: list[tuple[int, int, float]] = []
    for edge in edges:
        if len(edge) == 2:
            u, v = int(edge[0]), int(edge[1])
            w = 1.0
        elif len(edge) == 3:
            u, v, w = int(edge[0]), int(edge[1]), float(edge[2])
        else:
            raise ValueError(f"Edge must be (u, v) or (u, v, weight), got {edge!r}.")
        if not (0 <= u < num_nodes and 0 <= v < num_nodes):
            raise HUBOCompilationError(
                f"Edge ({u}, {v}) out of bounds for num_nodes={num_nodes}."
            )
        if u == v:
            raise HUBOCompilationError(f"Self-loop ({u}, {v}) is not allowed in Max-Cut.")
        hubo.add_linear(u, -w)
        hubo.add_linear(v, -w)
        hubo.add_quadratic(u, v, 2.0 * w)
        normalized_edges.append((u, v, w))

    return GenericHUBOInstance(
        name=name,
        domain="maxcut",
        hubo=hubo,
        metadata={
            "num_nodes": int(num_nodes),
            "num_edges": len(normalized_edges),
            "edges": normalized_edges,
        },
    )


def evaluate_maxcut_bitstring(
    bitstring: str | Sequence[int],
    edges: Sequence[tuple[int, int, float]] | Sequence[tuple[int, int]],
) -> float:
    """Compute exact weighted cut value for a binary vertex partition."""
    if isinstance(bitstring, str):
        cleaned = bitstring.strip()
        if any(ch not in ("0", "1") for ch in cleaned):
            raise ValueError(f"Bitstring must contain only '0' and '1', got {bitstring!r}.")
        bits = [int(ch) for ch in cleaned]
    else:
        bits = [int(v) for v in bitstring]
    n = len(bits)

    cut_weight = 0.0
    for edge in edges:
        if len(edge) == 2:
            u, v = int(edge[0]), int(edge[1])
            w = 1.0
        else:
            u, v, w = int(edge[0]), int(edge[1]), float(edge[2])
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"Edge ({u}, {v}) out of bounds for bitstring length {n}.")
        if bits[u] != bits[v]:
            cut_weight += w
    return round(cut_weight, 6)


def generate_sample_maxcut(
    num_nodes: int = 6,
    seed: int = 42,
) -> list[tuple[int, int, float]]:
    """Generate a deterministic weighted graph (ring + random chords) for Max-Cut."""
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}.")
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for i in range(num_nodes):
        u, v = min(i, (i + 1) % num_nodes), max(i, (i + 1) % num_nodes)
        if u != v and (u, v) not in seen:
            seen.add((u, v))
            edges.append((u, v, round(float(rng.uniform(0.5, 2.0)), 3)))
    for i in range(num_nodes):
        j = (i + 2) % num_nodes
        u, v = min(i, j), max(i, j)
        if u != v and (u, v) not in seen and rng.random() < 0.65:
            seen.add((u, v))
            edges.append((u, v, round(float(rng.uniform(0.5, 2.0)), 3)))
    return edges


def _parse_index_tuple(raw_key: str, expected_arity: int) -> tuple[int, ...]:
    parts = [p.strip() for p in str(raw_key).split(",") if p.strip() != ""]
    if len(parts) != expected_arity:
        raise HUBOCompilationError(
            f"Expected {expected_arity} comma-separated integer indices in key {raw_key!r}."
        )
    try:
        indices = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise HUBOCompilationError(
            f"Non-integer variable index in HUBO key {raw_key!r}."
        ) from exc
    return indices


def load_hubo_from_json(
    path_or_dict: str | Path | dict[str, Any],
) -> GenericHUBOInstance:
    """
    Load a portable QUBO/3-body HUBO JSON specification into a `GenericHUBOInstance`
    with strict schema and index bounds validation.

    Expected JSON schema:
        {
          "name": "optional-name",
          "num_variables": 4,
          "constant_offset": 0.0,
          "linear": {"0": -1.5, "1": 0.5},
          "quadratic": {"0,1": 2.0},
          "cubic": {"0,1,2": 0.75},
          "variable_labels": ["x0", "x1", "x2", "x3"]
        }
    """
    if isinstance(path_or_dict, (str, Path)):
        src_path = Path(path_or_dict)
        if not src_path.exists():
            raise FileNotFoundError(f"HUBO JSON file not found: {src_path}")
        payload = json.loads(src_path.read_text(encoding="utf-8"))
        default_name = src_path.stem
    elif isinstance(path_or_dict, dict):
        payload = path_or_dict
        default_name = "Custom-JSON-HUBO"
    else:
        raise TypeError(
            f"load_hubo_from_json expects a Path, str, or dict; got {type(path_or_dict).__name__}."
        )

    if not isinstance(payload, dict):
        raise HUBOCompilationError("HUBO JSON root must be an object/dictionary.")
    if "num_variables" not in payload:
        raise HUBOCompilationError("HUBO JSON missing required integer field 'num_variables'.")

    raw_n = payload["num_variables"]
    if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1:
        raise HUBOCompilationError(
            f"'num_variables' must be a positive integer, got {raw_n!r}."
        )
    n = raw_n

    labels_raw = payload.get("variable_labels")
    if labels_raw is not None:
        if not isinstance(labels_raw, list) or len(labels_raw) != n:
            raise HUBOCompilationError(
                f"'variable_labels' must be a list of length {n}."
            )
        labels = [str(lbl) for lbl in labels_raw]
    else:
        labels = [f"x_{i}" for i in range(n)]

    constant_offset = float(payload.get("constant_offset", 0.0))
    hubo = HUBOPolynomial(
        num_variables=n,
        constant_offset=constant_offset,
        variable_labels=labels,
    )

    linear_raw = payload.get("linear", {})
    if not isinstance(linear_raw, dict):
        raise HUBOCompilationError("'linear' must be a mapping of index -> weight.")
    for key, val in linear_raw.items():
        (i,) = _parse_index_tuple(key, 1)
        hubo.add_linear(i, float(val))

    quad_raw = payload.get("quadratic", {})
    if not isinstance(quad_raw, dict):
        raise HUBOCompilationError("'quadratic' must be a mapping of 'i,j' -> weight.")
    for key, val in quad_raw.items():
        i, j = _parse_index_tuple(key, 2)
        hubo.add_quadratic(i, j, float(val))

    cubic_raw = payload.get("cubic", {})
    if not isinstance(cubic_raw, dict):
        raise HUBOCompilationError("'cubic' must be a mapping of 'i,j,k' -> weight.")
    for key, val in cubic_raw.items():
        i, j, k = _parse_index_tuple(key, 3)
        hubo.add_cubic(i, j, k, float(val))

    return GenericHUBOInstance(
        name=str(payload.get("name", default_name)),
        domain="json",
        hubo=hubo,
        metadata={
            "num_variables": n,
            "num_linear_terms": len(hubo.linear),
            "num_quadratic_terms": len(hubo.quadratic),
            "num_cubic_terms": len(hubo.cubic),
        },
    )
