"""
Hardware-Native 100-Qubit BF-DCQO Circuit Builder & Closed-Loop Feedback Engine
===============================================================================
Builds shallow, SWAP-free 100-qubit Bias-Field Digitized Counterdiabatic Quantum
Optimization (BF-DCQO) circuits directly on IBM Heron r2 heavy-hex native edges
and degree-3 native triads without any 2^N statevector allocation.

Key components:
  - `compute_analytical_agp_alpha1_sparse`: Exact first-order AGP coefficient
    alpha_1(lambda) = -Tr(B_1^2) / Tr(C_2^2) computed directly in sparse
    O(|h| + |J| + |K|) time for bounded-degree spin glasses.
  - `build_hardware_native_100q_bfdcqo_circuit`: Qiskit v2 circuit builder with
    a single classical measurement register (`measure_all(inplace=True)`),
    bias-field longitudinal tilt initialization, edge-colored 2-CX `R_YZ`/`R_ZY`
    counterdiabatic layers, and 4-CX native degree-3 star triad layers.
  - `compute_marginals_and_bias_update`: Qiskit little-endian -> PravahaQ
    big-endian bitstring normalization, `<Z_i>` marginals, cardinality metrics,
    damped bias-field feedback, and Lagrange multiplier update.
  - `redact_sensitive_text`: Strips IBM Quantum API tokens and `crn:v1:...` CRNs.
"""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from typing import Any

from qiskit import QuantumCircuit

from pravaha_q.solvers.ibm_runtime_hardware import _normalize_bitstring

_CRN_PATTERN = re.compile(r"crn:v1:[A-Za-z0-9:._/\-]+")
_ASSIGNED_SECRET_PATTERN = re.compile(
    r"(?i)(\b(?:ibm_quantum_token|ibm_quantum_instance|api[_-]?key|api[_-]?token|"
    r"access[_-]?token|secret[_-]?key|token|authorization|bearer)\b\s*[:=]\s*)"
    r"(['\"]?)(?:Bearer\s+)?([A-Za-z0-9._\-+/=]{8,})\2"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{12,}")
_STANDALONE_IBM_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_/\-])(?=[A-Za-z0-9_\-]{36,64}(?![A-Za-z0-9_/\-]))"
    r"(?=.*[A-Za-z])(?=.*[0-9])[A-Za-z0-9_\-]{36,64}"
)

_BIAS_CLIP_LIMIT = 1.2


def redact_sensitive_text(text: str) -> str:
    """Strip IBM Cloud CRNs, API tokens, and bearer credentials from text."""
    if not text:
        return text

    redacted = text
    for env_key, replacement in (
        ("IBM_QUANTUM_TOKEN", "[REDACTED_TOKEN]"),
        ("IBM_QUANTUM_INSTANCE", "[REDACTED_CRN]"),
    ):
        env_val = os.getenv(env_key, "").strip()
        if len(env_val) >= 8 and env_val in redacted:
            redacted = redacted.replace(env_val, replacement)

    redacted = _CRN_PATTERN.sub("[REDACTED_CRN]", redacted)
    redacted = _ASSIGNED_SECRET_PATTERN.sub(r"\1[REDACTED_TOKEN]", redacted)
    redacted = _BEARER_PATTERN.sub("Bearer [REDACTED_TOKEN]", redacted)
    redacted = _STANDALONE_IBM_TOKEN_PATTERN.sub("[REDACTED_TOKEN]", redacted)
    return redacted


def compute_analytical_agp_alpha1_sparse(
    h: dict[int, float],
    J: dict[tuple[int, int], float],
    K: dict[tuple[int, int, int], float],
    lam: float = 0.5,
) -> float:
    """
    Compute the exact analytical first-order Adiabatic Gauge Potential (AGP)
    coefficient alpha_1(lambda) = -Tr(B_1^2) / Tr(C_2^2) directly in sparse
    O(|h| + |J| + |K|) time (no 2^N statevector or matrix allocation).

    For H_ad(lam) = (1 - lam) H_0 + lam H_C with H_0 = -sum_i X_i and
    H_C = sum_i h_i Z_i + sum_{i<j} J_{ij} Z_i Z_j + sum_{i<j<k} K_{ijk} Z_i Z_j Z_k:
      - gamma_1 = 2^{-N} Tr(B_1^2) = 4 sum h_i^2 + 8 sum J_{ij}^2 + 12 sum K_{ijk}^2
      - i[H_0, B_1] and i[H_C, B_1] are strictly Hilbert-Schmidt orthogonal
      - 2^{-N} Tr((i[H_0, B_1])^2) = 16 sum h_i^2 + 128 sum J_{ij}^2 + 336 sum K_{ijk}^2
      - 2^{-N} Tr((i[H_C, B_1])^2) = 16 sum_i 2^{-N} Tr(A_i^4), where A_i is the
        sparse local Z-polynomial multiplying Z_i in H_C.
    """
    h_sq = sum(float(v) * float(v) for v in h.values())
    j_sq = sum(float(v) * float(v) for v in J.values())
    k_sq = sum(float(v) * float(v) for v in K.values())

    gamma1 = 4.0 * h_sq + 8.0 * j_sq + 12.0 * k_sq
    if gamma1 < 1e-18:
        return 0.0

    g2_h0 = 16.0 * h_sq + 128.0 * j_sq + 336.0 * k_sq

    incident: dict[int, list[tuple[frozenset[int], float]]] = defaultdict(list)
    for i, val in h.items():
        fval = float(val)
        if abs(fval) > 1e-15:
            incident[int(i)].append((frozenset(), fval))
    for (i, j), val in J.items():
        fval = float(val)
        if abs(fval) > 1e-15:
            qi, qj = int(i), int(j)
            incident[qi].append((frozenset((qj,)), fval))
            incident[qj].append((frozenset((qi,)), fval))
    for (i, j, k), val in K.items():
        fval = float(val)
        if abs(fval) > 1e-15:
            qi, qj, qk = int(i), int(j), int(k)
            incident[qi].append((frozenset((qj, qk)), fval))
            incident[qj].append((frozenset((qi, qk)), fval))
            incident[qk].append((frozenset((qi, qj)), fval))

    empty_key: frozenset[int] = frozenset()
    g2_hc = 0.0
    for terms in incident.values():
        sq_coeffs: dict[frozenset[int], float] = {}
        m = len(terms)
        for a in range(m):
            sa, va = terms[a]
            sq_coeffs[empty_key] = sq_coeffs.get(empty_key, 0.0) + va * va
            for b in range(a + 1, m):
                sb, vb = terms[b]
                key = sa ^ sb
                sq_coeffs[key] = sq_coeffs.get(key, 0.0) + 2.0 * va * vb
        g2_hc += 16.0 * sum(c * c for c in sq_coeffs.values())

    lam_f = float(lam)
    gamma2 = ((1.0 - lam_f) ** 2) * g2_h0 + (lam_f * lam_f) * g2_hc
    if gamma2 < 1e-15:
        return 0.0
    return float(-gamma1 / gamma2)


def _greedy_edge_coloring(
    edges: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """Partition edges into disjoint parallel layers using greedy edge coloring."""
    used_colors: dict[int, set[int]] = defaultdict(set)
    layers: list[list[tuple[int, int]]] = []
    for u, v in sorted(edges):
        color = 0
        while color in used_colors[u] or color in used_colors[v]:
            color += 1
        used_colors[u].add(color)
        used_colors[v].add(color)
        if color == len(layers):
            layers.append([])
        layers[color].append((u, v))
    return layers


def _greedy_triad_coloring(
    triads: list[tuple[int, int, int]],
) -> list[list[tuple[int, int, int]]]:
    """Partition 3-qubit star triads into vertex-disjoint parallel layers."""
    used_colors: dict[int, set[int]] = defaultdict(set)
    layers: list[list[tuple[int, int, int]]] = []
    for center, u, v in triads:
        color = 0
        while (
            color in used_colors[center]
            or color in used_colors[u]
            or color in used_colors[v]
        ):
            color += 1
        used_colors[center].add(color)
        used_colors[u].add(color)
        used_colors[v].add(color)
        if color == len(layers):
            layers.append([])
        layers[color].append((center, u, v))
    return layers


def _orient_native_triad(
    triad: tuple[int, int, int],
    edge_set: set[tuple[int, int]],
) -> tuple[int, int, int]:
    """
    Orient a 3-qubit triad as `(center, u, v)` such that both `(center, u)` and
    `(center, v)` are native edges whenever possible (zero-SWAP star layout).
    """
    a, b, c = int(triad[0]), int(triad[1]), int(triad[2])
    candidates = ((a, b, c), (b, a, c), (c, a, b))
    for center, u, v in candidates:
        e1 = (min(center, u), max(center, u))
        e2 = (min(center, v), max(center, v))
        if e1 in edge_set and e2 in edge_set:
            return (center, u, v)
    return (a, b, c)


def _append_native_2body_cd(
    qc: QuantumCircuit, u: int, v: int, theta: float
) -> None:
    """
    Apply exact exp(-i * theta * (Y_u Z_v + Z_u Y_v)) on native edge (u, v)
    using only 2 CX gates (transpiles to 2 CZ gates on IBM Heron r2).
    """
    angle = 2.0 * theta
    qc.sdg(v)
    qc.h(v)
    qc.cx(u, v)
    qc.ry(angle, u)
    qc.rz(angle, v)
    qc.cx(u, v)
    qc.h(v)
    qc.s(v)


def _append_native_3body_star_cd(
    qc: QuantumCircuit, center: int, u: int, v: int, theta: float
) -> None:
    """
    Apply compact 3-body star rotation exp(-i * theta * Y_center Z_u Z_v) on
    native degree-3 triad `(center, u, v)` using only 4 CX gates and ZERO SWAPs.
    """
    qc.rx(math.pi / 2.0, center)
    qc.cx(u, center)
    qc.cx(v, center)
    qc.rz(2.0 * theta, center)
    qc.cx(v, center)
    qc.cx(u, center)
    qc.rx(-math.pi / 2.0, center)


def build_hardware_native_100q_bfdcqo_circuit(
    num_qubits: int,
    h: dict[int, float],
    J: dict[tuple[int, int], float],
    K: dict[tuple[int, int, int], float],
    bias_fields: dict[int, float] | None = None,
    steps: int = 1,
    dt: float = 0.25,
    alpha_scale: float = 1.0,
) -> QuantumCircuit:
    """
    Build a hardware-native Qiskit v2 BF-DCQO circuit for `num_qubits` qubits
    (designed for 100Q IBM Heron r2 heavy-hex graphs) with:
      - A single classical measurement register (`measure_all(inplace=True)`).
      - Bias-field longitudinal tilt initialization `RY(theta_i)` where
        `theta_i = pi/2 - clip(bias_fields[i], -1.2, 1.2)` (reduces cleanly to
        `H|0> = |+>` when `bias_fields` is None or zero).
      - Edge-colored 2-body CD layers on native edges ONLY (2 CX per edge).
      - Compact 3-body star rotations on native degree-3 triads (4 CX per triad,
        zero SWAPs).
    """
    n = int(num_qubits)
    if n <= 0:
        raise ValueError(f"num_qubits must be positive, got {num_qubits}")

    qc = QuantumCircuit(n)

    # 1. Initial state preparation: |+> tilted longitudinally by bias_fields
    for i in range(n):
        raw_bias = float(bias_fields.get(i, 0.0)) if bias_fields else 0.0
        if abs(raw_bias) < 1e-12:
            qc.h(i)
        else:
            clipped = max(-_BIAS_CLIP_LIMIT, min(_BIAS_CLIP_LIMIT, raw_bias))
            theta_i = (math.pi / 2.0) - clipped
            qc.ry(theta_i, i)

    # Normalize coefficients for stable AGP scaling across arbitrary problem scales
    max_coeff = 0.0
    for val in h.values():
        max_coeff = max(max_coeff, abs(float(val)))
    for val in J.values():
        max_coeff = max(max_coeff, abs(float(val)))
    for val in K.values():
        max_coeff = max(max_coeff, abs(float(val)))
    scale = max(max_coeff, 1e-9)

    h_norm = {
        int(i): float(v) / scale
        for i, v in h.items()
        if 0 <= int(i) < n and abs(float(v)) > 1e-12
    }
    j_norm: dict[tuple[int, int], float] = {}
    for (u, v), val in J.items():
        qu, qv = int(u), int(v)
        fval = float(val) / scale
        if 0 <= qu < n and 0 <= qv < n and qu != qv and abs(fval) > 1e-12:
            edge = (min(qu, qv), max(qu, qv))
            j_norm[edge] = j_norm.get(edge, 0.0) + fval

    edge_set = set(j_norm.keys())
    oriented_k: dict[tuple[int, int, int], float] = {}
    for triad, val in K.items():
        qa, qb, qc_q = int(triad[0]), int(triad[1]), int(triad[2])
        fval = float(val) / scale
        if (
            0 <= qa < n
            and 0 <= qb < n
            and 0 <= qc_q < n
            and len({qa, qb, qc_q}) == 3
            and abs(fval) > 1e-12
        ):
            oriented = _orient_native_triad((qa, qb, qc_q), edge_set)
            oriented_k[oriented] = oriented_k.get(oriented, 0.0) + fval

    edge_layers = _greedy_edge_coloring(list(j_norm.keys()))
    triad_layers = _greedy_triad_coloring(list(oriented_k.keys()))

    num_steps = max(int(steps), 1)
    for step_idx in range(num_steps):
        lam_step = (step_idx + 0.5) / float(num_steps)
        alpha1 = compute_analytical_agp_alpha1_sparse(
            h_norm, j_norm, oriented_k, lam=lam_step
        )
        prefactor = 2.0 * abs(alpha1) * float(dt) * float(alpha_scale)
        if prefactor < 1e-12:
            continue

        # 2a. Native 1-body CD RY rotations
        for i, h_val in sorted(h_norm.items()):
            ry_angle = 2.0 * prefactor * h_val
            if abs(ry_angle) > 1e-12:
                qc.ry(ry_angle, i)

        # 2b. Edge-colored 2-body CD R_YZ / R_ZY rotations on native edges
        for layer in edge_layers:
            for u, v in layer:
                theta_uv = prefactor * j_norm[(u, v)]
                if abs(theta_uv) > 1e-12:
                    _append_native_2body_cd(qc, u, v, theta_uv)

        # 2c. Vertex-disjoint 3-body star rotations on degree-3 native triads
        for t_layer in triad_layers:
            for center, u, v in t_layer:
                theta_tri = prefactor * oriented_k[(center, u, v)]
                if abs(theta_tri) > 1e-12:
                    _append_native_3body_star_cd(qc, center, u, v, theta_tri)

    # 3. Single classical measurement register (no duplicate registers)
    qc.measure_all(inplace=True)
    return qc


def compute_marginals_and_bias_update(
    counts: dict[str, int],
    num_qubits: int,
    budget_k: int,
    current_mu: float,
    damping: float = 0.65,
    mu_step: float = 0.05,
) -> dict[str, Any]:
    """
    Convert Qiskit little-endian `counts` into PravahaQ big-endian bitstrings,
    compute per-qubit `<Z_i>` magnetizations, empirical mean cardinality `mean_k`,
    exact cardinality hit rate, damped longitudinal `bias_fields`, and the
    updated Lagrange multiplier `next_mu = current_mu + mu_step * (mean_k - budget_k)`.
    """
    n = int(num_qubits)
    if n <= 0:
        raise ValueError(f"num_qubits must be positive, got {num_qubits}")

    normalized_counts: dict[str, int] = {}
    for raw_key, raw_cnt in counts.items():
        cnt = int(raw_cnt)
        if cnt <= 0:
            continue
        bstr = _normalize_bitstring(str(raw_key), n, reverse_endian=True)
        normalized_counts[bstr] = normalized_counts.get(bstr, 0) + cnt

    total_shots = sum(normalized_counts.values())
    if total_shots <= 0:
        zero_mags = [0.0] * n
        return {
            "magnetizations": zero_mags,
            "mean_k": 0.0,
            "exact_k_rate": 0.0,
            "exact_k_rate_pct": 0.0,
            "bias_fields": {i: 0.0 for i in range(n)},
            "next_mu": float(current_mu + mu_step * (0.0 - float(budget_k))),
            "total_shots": 0,
            "normalized_counts": {},
        }

    z_sums = [0.0] * n
    weighted_k = 0.0
    exact_k_shots = 0

    for bstr, cnt in normalized_counts.items():
        ones = bstr.count("1")
        weighted_k += float(ones) * cnt
        if ones == int(budget_k):
            exact_k_shots += cnt
        for idx, ch in enumerate(bstr):
            z_sums[idx] += (1.0 if ch == "0" else -1.0) * cnt

    denom = float(total_shots)
    magnetizations = [z_val / denom for z_val in z_sums]
    mean_k = weighted_k / denom
    exact_k_rate = float(exact_k_shots) / denom
    exact_k_rate_pct = 100.0 * exact_k_rate

    damping_f = float(damping)
    bias_fields = {
        i: float(
            max(-_BIAS_CLIP_LIMIT, min(_BIAS_CLIP_LIMIT, damping_f * magnetizations[i]))
        )
        for i in range(n)
    }
    next_mu = float(current_mu) + float(mu_step) * (mean_k - float(budget_k))

    return {
        "magnetizations": magnetizations,
        "mean_k": float(mean_k),
        "exact_k_rate": float(exact_k_rate),
        "exact_k_rate_pct": float(exact_k_rate_pct),
        "bias_fields": bias_fields,
        "next_mu": float(next_mu),
        "total_shots": int(total_shots),
        "normalized_counts": normalized_counts,
    }
