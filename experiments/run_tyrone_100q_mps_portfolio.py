"""
PravahaQ — 100-Qubit Hardware-Native Sparse MPS Portfolio Benchmark CLI
=======================================================================
Reproducible tensor-network surrogate benchmark for the 100-asset sparse
heavy-hex BF-DCQO portfolio optimization circuit (where 2^100 statevector
simulation is physically impossible).

Features:
  1. Uses PravahaQ's genuine 1D `MPSSimulator` (`numpy` Xeon CPU / `cupy` Tesla T4 GPU).
  2. Applies Reverse Cuthill-McKee (`scipy.sparse.csgraph.reverse_cuthill_mckee`)
     or BFS linear qubit ordering to the heavy-hex coupling graph to minimize
     1D MPS SWAP-chain distance and bond-dimension growth.
  3. Integrates automatically with `pravaha_q.domain.utility_portfolio_100q`
     when present, with a deterministic standalone sparse heavy-hex fallback.
  4. Resume-safe JSON output (`schema_version: "pravahaq.tyrone_100q_mps.v1"`)
     keyed by `(num_qubits, chi, backend)` with explicit CuPy VRAM pool cleanup.

Modes:
  - `smoke`: N=16, chi=8, shots=128 on CPU `numpy` (<3s, laptop-safe).
  - `full`:  N=100, chi in [16, 32, 64], shots=2048, auto-detecting `cupy` GPU.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import platform
import socket
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pravaha_q.compiler.circuit_ir import QuantumCircuitIR, build_bf_dcqo_circuit_ir  # noqa: E402
from pravaha_q.compiler.paulihedral_router import cancel_algebraic_gates  # noqa: E402
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass  # noqa: E402
from pravaha_q.tensor_network.gpu_backend import (  # noqa: E402
    BackendRequest,
    ComplexDTypeName,
    resolve_array_backend,
    synchronize,
)
from pravaha_q.tensor_network.mps_simulator import MPSSimulator  # noqa: E402
from pravaha_q.version import __version__ as PRAVAHA_VERSION  # noqa: E402

SCHEMA_VERSION = "pravahaq.tyrone_100q_mps.v1"
DEFAULT_OUTPUT_JSON = (
    ROOT_DIR
    / "experiments"
    / "results"
    / "tyrone_runs_batch2"
    / "tyrone_100q_mps_portfolio.json"
)


@dataclass(frozen=True)
class PortfolioMPSProblem:
    """Sparse heavy-hex portfolio problem container for MPS surrogate runs."""

    num_qubits: int
    edges: tuple[tuple[int, int], ...]
    expected_returns: np.ndarray
    diagonal_risk: np.ndarray
    edge_risk: dict[tuple[int, int], float]
    risk_aversion: float
    target_cardinality: int
    ising: IsingSpinGlass
    topology: str = "heavy_hex"
    source: str = "internal_fallback"
    repair_fn: Callable[[np.ndarray], np.ndarray] | None = None
    objective_fn: Callable[[np.ndarray], float] | None = None

    def evaluate_objective(self, bits: np.ndarray) -> float:
        """Evaluate quadratic portfolio objective (lower is better)."""
        if self.objective_fn is not None:
            return float(self.objective_fn(bits))
        x = np.asarray(bits, dtype=np.float64)
        linear_term = float(np.dot(self.risk_aversion * self.diagonal_risk - self.expected_returns, x))
        quad_term = 0.0
        for (u, v), cov in self.edge_risk.items():
            if x[u] != 0.0 and x[v] != 0.0:
                quad_term += 2.0 * self.risk_aversion * cov
        return linear_term + quad_term


def build_heavy_hex_graph(num_nodes: int) -> list[tuple[int, int]]:
    """
    Construct a connected 2D IBM heavy-hex lattice graph (max degree <= 3)
    with `num_nodes` vertices.

    Layout: horizontal chains of length `row_len` connected by alternating
    vertical bridge qubits between adjacent rows (staggered every 4 columns).
    """
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}.")

    # Choose aspect ratio (~4-5 horizontal chains for N=100, 2-3 for N=16)
    # so the 2D lattice has genuine heavy-hex cycles and bounded RCM bandwidth.
    num_rows = max(2, min(6, int(round(math.sqrt(num_nodes / 3.5)))))
    row_len = max(4, int(math.ceil((num_nodes * 0.85) / num_rows)))
    # Ensure row_len is odd so staggered bridges align cleanly
    if row_len % 2 == 0:
        row_len += 1

    # Expand rows/columns until we have at least `num_nodes` vertices
    def _assemble_grid(rows: int, cols: int) -> tuple[int, list[tuple[int, int]]]:
        node_grid: dict[tuple[str, int, int], int] = {}
        edges: list[tuple[int, int]] = []
        idx = 0

        # Place horizontal row nodes first
        for r in range(rows):
            for c in range(cols):
                node_grid[("row", r, c)] = idx
                idx += 1

        # Horizontal backbone edges
        for r in range(rows):
            for c in range(cols - 1):
                u = node_grid[("row", r, c)]
                v = node_grid[("row", r, c + 1)]
                edges.append((u, v))

        # Place staggered vertical bridge nodes between rows r and r+1
        for r in range(rows - 1):
            offset = 0 if (r % 2 == 0) else 2
            for c in range(offset, cols, 4):
                bridge_id = idx
                idx += 1
                top_id = node_grid[("row", r, c)]
                bot_id = node_grid[("row", r + 1, c)]
                edges.append((top_id, bridge_id))
                edges.append((bridge_id, bot_id))

        return idx, edges

    total_nodes, full_edges = _assemble_grid(num_rows, row_len)
    while total_nodes < num_nodes:
        row_len += 2
        total_nodes, full_edges = _assemble_grid(num_rows, row_len)

    # Extract a connected induced subgraph of exact size `num_nodes` via BFS
    # from node 0, then preserve original index ordering so raw bandwidth reflects
    # the unoptimized 2D lattice indexing before RCM reordering.
    adj: list[list[int]] = [[] for _ in range(total_nodes)]
    for u, v in full_edges:
        adj[u].append(v)
        adj[v].append(u)

    visited: set[int] = {0}
    queue: deque[int] = deque([0])
    while queue and len(visited) < num_nodes:
        curr = queue.popleft()
        for nbr in adj[curr]:
            if nbr not in visited:
                visited.add(nbr)
                queue.append(nbr)
                if len(visited) >= num_nodes:
                    break

    kept = sorted(visited)
    remap = {old: new for new, old in enumerate(kept)}
    sub_edges: set[tuple[int, int]] = set()
    for u, v in full_edges:
        if u in remap and v in remap:
            a, b = remap[u], remap[v]
            if a != b:
                sub_edges.add((min(a, b), max(a, b)))

    return sorted(sub_edges)


def compute_graph_bandwidth(
    num_nodes: int,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    ordering: list[int] | np.ndarray | None = None,
) -> int:
    """
    Compute maximum 1D edge span `max_{(u, v) in E} |pos[u] - pos[v]|`.

    If `ordering` is provided, `ordering[pos] = original_node`, so `pos` is the
    inverse permutation mapping original node index -> 1D MPS chain site.
    """
    if not edges:
        return 0
    if ordering is None:
        pos = list(range(num_nodes))
    else:
        pos = [0] * num_nodes
        for site, node in enumerate(ordering):
            pos[int(node)] = site
    return max(abs(pos[u] - pos[v]) for u, v in edges)


def _bfs_linear_ordering(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:
    """Fallback BFS linear ordering starting from a minimum-degree peripheral node."""
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for nbrs in adj:
        nbrs.sort()

    # Pseudo-peripheral start: min-degree node, then farthest node from it
    start = min(range(num_nodes), key=lambda i: (len(adj[i]), i))
    order: list[int] = []
    seen = [False] * num_nodes

    def _bfs_from(seed_node: int) -> list[int]:
        local_seen = [False] * num_nodes
        q: deque[int] = deque([seed_node])
        local_seen[seed_node] = True
        seq: list[int] = []
        while q:
            cur = q.popleft()
            seq.append(cur)
            for nb in sorted(adj[cur], key=lambda x: (len(adj[x]), x)):
                if not local_seen[nb]:
                    local_seen[nb] = True
                    q.append(nb)
        return seq

    first_pass = _bfs_from(start)
    peripheral = first_pass[-1] if first_pass else start
    for seed_node in [peripheral, *range(num_nodes)]:
        if seen[seed_node]:
            continue
        q: deque[int] = deque([seed_node])
        seen[seed_node] = True
        while q:
            cur = q.popleft()
            order.append(cur)
            for nb in sorted(adj[cur], key=lambda x: (len(adj[x]), x)):
                if not seen[nb]:
                    seen[nb] = True
                    q.append(nb)
    return order


def compute_low_bandwidth_ordering(
    num_nodes: int,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    method: str = "rcm",
) -> tuple[list[int], int, int]:
    """
    Compute a low-bandwidth 1D linear ordering `perm` (`perm[mps_site] = orig_node`)
    for the sparse coupling graph.

    Returns `(perm, original_max_bandwidth, reordered_max_bandwidth)`.
    """
    edge_list = list(edges)
    orig_bw = compute_graph_bandwidth(num_nodes, edge_list, ordering=None)
    if num_nodes <= 2 or not edge_list or method == "natural":
        return list(range(num_nodes)), orig_bw, orig_bw

    if method == "bfs":
        perm = _bfs_linear_ordering(num_nodes, edge_list)
        reordered_bw = compute_graph_bandwidth(num_nodes, edge_list, ordering=perm)
        return perm, orig_bw, reordered_bw

    if method != "rcm":
        raise ValueError(f"Unsupported ordering method {method!r}. Expected 'rcm', 'bfs', or 'natural'.")

    rows: list[int] = []
    cols: list[int] = []
    for u, v in edge_list:
        rows.extend((u, v))
        cols.extend((v, u))
    data = np.ones(len(rows), dtype=np.int8)
    adj_csr = csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
    rcm_perm = [int(x) for x in reverse_cuthill_mckee(adj_csr, symmetric_mode=True)]
    rcm_bw = compute_graph_bandwidth(num_nodes, edge_list, ordering=rcm_perm)

    # Compare against BFS ordering and pick whichever gives tighter bandwidth
    bfs_perm = _bfs_linear_ordering(num_nodes, edge_list)
    bfs_bw = compute_graph_bandwidth(num_nodes, edge_list, ordering=bfs_perm)
    if bfs_bw < rcm_bw:
        return bfs_perm, orig_bw, bfs_bw
    return rcm_perm, orig_bw, rcm_bw


def _try_load_utility_portfolio_100q(
    num_qubits: int,
    seed: int,
) -> PortfolioMPSProblem | None:
    """
    Attempt to load `pravaha_q.domain.utility_portfolio_100q` if merged.
    Returns `None` cleanly if the module is not yet present.
    """
    try:
        mod = importlib.import_module("pravaha_q.domain.utility_portfolio_100q")
    except ModuleNotFoundError:
        return None

    # Look for a standard generator callable in the merged module
    builder = (
        getattr(mod, "build_utility_portfolio_100q", None)
        or getattr(mod, "generate_utility_portfolio_100q", None)
        or getattr(mod, "create_utility_portfolio_problem", None)
    )
    if not callable(builder):
        return None

    try:
        inst = builder(num_assets=num_qubits, seed=seed)
    except TypeError:
        try:
            inst = builder(num_qubits=num_qubits, seed=seed)
        except TypeError:
            inst = builder(seed=seed)

    ising = getattr(inst, "ising", None)
    if ising is None and hasattr(inst, "to_ising"):
        ising = inst.to_ising()
    if not isinstance(ising, IsingSpinGlass):
        return None

    edges = tuple(sorted((min(u, v), max(u, v)) for u, v in ising.j_quadratic))
    expected_returns = np.asarray(
        getattr(inst, "expected_returns", np.zeros(ising.num_qubits, dtype=np.float64)),
        dtype=np.float64,
    )
    diag_risk = np.asarray(
        getattr(inst, "diagonal_risk", np.ones(ising.num_qubits, dtype=np.float64) * 0.04),
        dtype=np.float64,
    )
    edge_risk = dict(getattr(inst, "edge_risk", {e: abs(float(v)) for e, v in ising.j_quadratic.items()}))
    risk_aversion = float(getattr(inst, "risk_aversion", 0.5))
    target_k = int(getattr(inst, "target_cardinality", max(2, ising.num_qubits // 5)))

    raw_repair = (
        getattr(inst, "repair_bitstring", None)
        or getattr(mod, "repair_portfolio_bitstring", None)
        or getattr(mod, "repair_cardinality_bitstring", None)
    )
    raw_obj = getattr(inst, "evaluate_objective", None) or getattr(mod, "evaluate_portfolio_objective", None)

    repair_fn: Callable[[np.ndarray], np.ndarray] | None = None
    if callable(raw_repair):
        def _repair_wrapper(bits: np.ndarray) -> np.ndarray:
            repaired = raw_repair(bits)
            if isinstance(repaired, tuple):
                repaired = repaired[0]
            return np.asarray(repaired, dtype=np.uint8)
        repair_fn = _repair_wrapper

    objective_fn: Callable[[np.ndarray], float] | None = None
    if callable(raw_obj):
        def _obj_wrapper(bits: np.ndarray) -> float:
            return float(raw_obj(bits))
        objective_fn = _obj_wrapper

    return PortfolioMPSProblem(
        num_qubits=ising.num_qubits,
        edges=edges,
        expected_returns=expected_returns,
        diagonal_risk=diag_risk,
        edge_risk=edge_risk,
        risk_aversion=risk_aversion,
        target_cardinality=target_k,
        ising=ising,
        topology=str(getattr(inst, "topology", "heavy_hex")),
        source="pravaha_q.domain.utility_portfolio_100q",
        repair_fn=repair_fn,
        objective_fn=objective_fn,
    )


def build_portfolio_mps_problem(
    num_qubits: int,
    seed: int = 42,
    risk_aversion: float = 0.5,
) -> PortfolioMPSProblem:
    """
    Build a hardware-native sparse heavy-hex portfolio problem for `num_qubits` assets.
    Uses `pravaha_q.domain.utility_portfolio_100q` if available; otherwise uses the
    deterministic internal heavy-hex portfolio generator.
    """
    merged = _try_load_utility_portfolio_100q(num_qubits=num_qubits, seed=seed)
    if merged is not None and merged.num_qubits == num_qubits:
        return merged

    rng = np.random.default_rng(seed)
    edges = tuple(build_heavy_hex_graph(num_qubits))
    target_k = max(2, int(round(0.2 * num_qubits)))

    expected_returns = rng.uniform(0.05, 0.22, size=num_qubits)
    diagonal_risk = rng.uniform(0.02, 0.09, size=num_qubits)
    edge_risk: dict[tuple[int, int], float] = {}
    for u, v in edges:
        # Realistic sparse pairwise asset covariance along heavy-hex edges
        cov = float(rng.uniform(-0.015, 0.045))
        edge_risk[(u, v)] = cov

    # Map quadratic objective f(x) = sum_i (lambda*d_i - mu_i) x_i
    # + sum_{(u,v) in E} 2*lambda*cov_{uv} x_u x_v
    # + local cardinality Lagrange multiplier gamma_k * (x_i - K/N)
    # into exact sparse IsingSpinGlass via x_i = (1 - z_i) / 2.
    # (Strict heavy-hex sparsity: zero all-to-all penalty terms!)
    const_offset = 0.0
    h_linear: dict[int, float] = {i: 0.0 for i in range(num_qubits)}
    j_quadratic: dict[tuple[int, int], float] = {}

    # Local chemical potential steering mean cardinality near target_k
    median_net = float(np.median(expected_returns - risk_aversion * diagonal_risk))
    chem_potential = median_net * (1.0 - (target_k / float(num_qubits)))

    for i in range(num_qubits):
        c_i = float(risk_aversion * diagonal_risk[i] - expected_returns[i] + chem_potential)
        const_offset += 0.5 * c_i
        h_linear[i] -= 0.5 * c_i

    for (u, v), cov in edge_risk.items():
        q_uv = 2.0 * risk_aversion * cov
        # q_uv * ((1 - z_u)/2) * ((1 - z_v)/2) = (q_uv/4) * (1 - z_u - z_v + z_u z_v)
        quarter = 0.25 * q_uv
        const_offset += quarter
        h_linear[u] -= quarter
        h_linear[v] -= quarter
        j_quadratic[(u, v)] = quarter

    ising = IsingSpinGlass(
        num_qubits=num_qubits,
        constant_offset=const_offset,
        h_linear=h_linear,
        j_quadratic=j_quadratic,
        k_cubic={},
    )
    return PortfolioMPSProblem(
        num_qubits=num_qubits,
        edges=edges,
        expected_returns=expected_returns,
        diagonal_risk=diagonal_risk,
        edge_risk=edge_risk,
        risk_aversion=risk_aversion,
        target_cardinality=target_k,
        ising=ising,
        topology="heavy_hex",
        source="internal_fallback",
        repair_fn=None,
        objective_fn=None,
    )


def permute_ising(ising: IsingSpinGlass, ordering: list[int]) -> IsingSpinGlass:
    """
    Relabel `ising` into 1D MPS site coordinates where `ordering[mps_site] = orig_node`.
    """
    orig_to_mps = {orig: site for site, orig in enumerate(ordering)}
    h_new = {orig_to_mps[i]: val for i, val in ising.h_linear.items()}
    j_new: dict[tuple[int, int], float] = {}
    for (u, v), val in ising.j_quadratic.items():
        a, b = orig_to_mps[u], orig_to_mps[v]
        pair = (min(a, b), max(a, b))
        j_new[pair] = j_new.get(pair, 0.0) + val
    k_new: dict[tuple[int, int, int], float] = {}
    for (u, v, w), val in ising.k_cubic.items():
        triad = tuple(sorted((orig_to_mps[u], orig_to_mps[v], orig_to_mps[w])))
        triad3 = (triad[0], triad[1], triad[2])
        k_new[triad3] = k_new.get(triad3, 0.0) + val
    return IsingSpinGlass(
        num_qubits=ising.num_qubits,
        constant_offset=ising.constant_offset,
        h_linear=h_new,
        j_quadratic=j_new,
        k_cubic=k_new,
    )


def count_mps_swap_gates(circuit: QuantumCircuitIR) -> int:
    """
    Count exact nearest-neighbor SWAP contractions executed by `MPSSimulator.evolve_circuit`.
    Each 2-qubit gate between sites `(u, v)` with span `d = |u - v| > 1` executes
    `2 * (d - 1)` adjacent SWAP contractions (forward + backward).
    """
    swaps = 0
    for op in circuit.ops:
        if len(op.qubits) == 2:
            dist = abs(op.qubits[0] - op.qubits[1])
            if op.name == "SWAP":
                swaps += 1 + (2 * max(dist - 1, 0))
            elif dist > 1:
                swaps += 2 * (dist - 1)
    return swaps


def _unpermute_bitstring(mps_bstr: str, ordering: list[int]) -> np.ndarray:
    """Convert an MPS-ordered bitstring back to original asset indices."""
    n = len(ordering)
    orig_bits = np.empty(n, dtype=np.uint8)
    for mps_site, orig_node in enumerate(ordering):
        orig_bits[orig_node] = 1 if mps_bstr[mps_site] == "1" else 0
    return orig_bits


def _collect_provenance(device_id: int, utility_available: bool) -> dict[str, Any]:
    """Collect reproducible software, git, and hardware provenance."""
    git_commit = "unknown"
    git_branch = "unknown"
    try:
        git_commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT_DIR,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            or "unknown"
        )
        git_branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=ROOT_DIR,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            or "unknown"
        )
    except (OSError, subprocess.SubprocessError):
        git_commit = "unknown"
        git_branch = "unknown"

    cupy_version: str | None = None
    gpu_model = "CPU-only"
    try:
        import cupy as cp  # type: ignore[import-not-found]

        cupy_version = str(getattr(cp, "__version__", "unknown"))
        if int(cp.cuda.runtime.getDeviceCount()) > 0:
            idx = min(max(int(device_id), 0), int(cp.cuda.runtime.getDeviceCount()) - 1)
            props = cp.cuda.runtime.getDeviceProperties(idx)
            raw_name = props.get("name", b"CUDA GPU")
            gpu_model = (
                raw_name.decode("utf-8", errors="replace")
                if isinstance(raw_name, (bytes, bytearray))
                else str(raw_name)
            )
    except (ImportError, RuntimeError):
        cupy_version = None
        gpu_model = "CPU-only"

    return {
        "git_commit": git_commit,
        "git_branch": git_branch,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "cupy_version": cupy_version,
        "gpu_model": gpu_model,
        "pravaha_q_version": PRAVAHA_VERSION,
        "utility_portfolio_100q_available": utility_available,
    }


def _free_cupy_memory_pools(xp: Any, is_gpu: bool) -> None:
    """Release CuPy default and pinned memory pools to prevent VRAM creep across chi sweeps."""
    if not is_gpu:
        return
    if hasattr(xp, "get_default_memory_pool"):
        xp.get_default_memory_pool().free_all_blocks()
    if hasattr(xp, "get_default_pinned_memory_pool"):
        xp.get_default_pinned_memory_pool().free_all_blocks()


def _read_cupy_peak_vram_mib(xp: Any, is_gpu: bool) -> float:
    """Return CuPy default memory pool high-water mark in MiB, or 0.0 on CPU."""
    if not is_gpu:
        return 0.0
    if hasattr(xp, "get_default_memory_pool"):
        pool = xp.get_default_memory_pool()
        return round(float(pool.total_bytes()) / (1024.0 * 1024.0), 3)
    return 0.0


def _resolve_effective_backend_name(
    backend: BackendRequest,
    chi: int,
    device_id: int,
) -> str:
    """Resolve the concrete backend (`'numpy'` or `'cupy'`) that `MPSSimulator` will use."""
    if backend == "numpy":
        return "numpy"
    if backend == "cupy":
        return resolve_array_backend("cupy", device_id=device_id).name
    # backend == "auto": mirror MPSSimulator's GPU crossover threshold
    resolved = resolve_array_backend("auto", device_id=device_id)
    if resolved.is_gpu and chi < 64:
        return "numpy"
    return resolved.name


def run_single_chi_benchmark(
    problem: PortfolioMPSProblem,
    reordered_circuit: QuantumCircuitIR,
    ordering: list[int],
    *,
    chi: int,
    shots: int,
    seed: int,
    backend: BackendRequest,
    dtype: ComplexDTypeName,
    device_id: int,
    sample_batch_size: int = 256,
) -> dict[str, Any]:
    """Execute one `(N, chi, backend)` MPS evolution + batched sampling run."""
    sim = MPSSimulator(
        max_bond_dim=chi,
        shots=shots,
        seed=seed,
        backend=backend,
        dtype=dtype,
        sample_batch_size=min(sample_batch_size, max(1, shots)),
        device_id=device_id if backend != "numpy" else None,
    )

    is_gpu = sim.array_backend.is_gpu
    _free_cupy_memory_pools(sim.xp, is_gpu)
    synchronize(sim.array_backend)

    t0 = time.perf_counter()
    tensors, trunc_err = sim.evolve_circuit(reordered_circuit)
    synchronize(sim.array_backend)
    t_evolve = time.perf_counter()

    achieved_chi = max(max(int(t.shape[0]), int(t.shape[2])) for t in tensors)
    counts = sim.sample_bitstrings(
        tensors,
        shots=shots,
        seed=seed,
        batch_size=sim.sample_batch_size,
    )
    synchronize(sim.array_backend)
    t_end = time.perf_counter()

    peak_vram_mib = _read_cupy_peak_vram_mib(sim.xp, is_gpu)

    # Free tensor chain and GPU pool promptly before host scoring
    del tensors
    _free_cupy_memory_pools(sim.xp, is_gpu)
    gc.collect()

    total_shots = max(sum(counts.values()), 1)
    card_sum = 0.0
    obj_sum = 0.0
    ising_sum = 0.0
    best_obj = float("inf")
    best_ising = float("inf")

    repaired_obj_sum = 0.0
    repaired_best_obj = float("inf")
    has_repair = problem.repair_fn is not None

    for mps_bstr, cnt in counts.items():
        orig_bits = _unpermute_bitstring(mps_bstr, ordering)
        card = int(orig_bits.sum())
        obj_val = problem.evaluate_objective(orig_bits)
        ising_val = problem.ising.evaluate_bitstring(orig_bits)

        card_sum += card * cnt
        obj_sum += obj_val * cnt
        ising_sum += ising_val * cnt
        if obj_val < best_obj:
            best_obj = obj_val
        if ising_val < best_ising:
            best_ising = ising_val

        if has_repair and problem.repair_fn is not None:
            rep_bits = problem.repair_fn(orig_bits)
            rep_obj = problem.evaluate_objective(rep_bits)
            repaired_obj_sum += rep_obj * cnt
            if rep_obj < repaired_best_obj:
                repaired_best_obj = rep_obj

    swap_gates = count_mps_swap_gates(reordered_circuit)
    return {
        "num_qubits": int(problem.num_qubits),
        "chi": int(chi),
        "backend": str(sim.backend_name),
        "backend_requested": str(backend),
        "dtype": str(dtype),
        "shots": int(shots),
        "elapsed_s": round(t_end - t0, 6),
        "evolve_s": round(t_evolve - t0, 6),
        "sample_s": round(t_end - t_evolve, 6),
        "peak_vram_mib": float(peak_vram_mib),
        "achieved_max_bond": int(achieved_chi),
        "truncation_error": round(float(trunc_err), 8),
        "swap_gate_count": int(swap_gates),
        "circuit_1q_gates": int(reordered_circuit.count_1q_gates()),
        "circuit_2q_gates": int(reordered_circuit.count_2q_gates()),
        "circuit_depth": int(reordered_circuit.depth()),
        "raw_mean_cardinality": round(card_sum / total_shots, 4),
        "best_objective": round(float(best_obj), 6),
        "mean_objective": round(obj_sum / total_shots, 6),
        "best_ising_energy": round(float(best_ising), 6),
        "mean_ising_energy": round(ising_sum / total_shots, 6),
        "repaired_best_objective": round(float(repaired_best_obj), 6) if has_repair else None,
        "repaired_mean_objective": round(repaired_obj_sum / total_shots, 6) if has_repair else None,
        "unique_bitstrings": int(len(counts)),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via sibling temp file to keep resume checkpoints crash-safe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _load_existing_runs(path: Path) -> list[dict[str, Any]]:
    """Load existing `chi_runs` rows from a prior JSON artifact for `--resume`."""
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []
    rows = raw.get("chi_runs")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _row_resume_key(row: dict[str, Any]) -> tuple[int, int, str]:
    """Canonical `(N, chi, backend)` resume key."""
    return (
        int(row["num_qubits"]),
        int(row["chi"]),
        str(row["backend"]),
    )


def run_benchmark_suite(
    *,
    mode: str = "smoke",
    backend: BackendRequest = "auto",
    dtype: ComplexDTypeName = "complex128",
    device_id: int = 0,
    seed: int = 42,
    num_qubits: int | None = None,
    chis: tuple[int, ...] | None = None,
    shots: int | None = None,
    ordering_method: str = "rcm",
    output_json: Path = DEFAULT_OUTPUT_JSON,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute the 100Q (or smoke 16Q) sparse heavy-hex MPS benchmark suite."""
    suite_t0 = time.perf_counter()

    if mode == "smoke":
        resolved_n = num_qubits if num_qubits is not None else 16
        resolved_chis = chis if chis is not None else (8,)
        resolved_shots = shots if shots is not None else 128
        effective_req_backend: BackendRequest = "numpy" if backend == "auto" else backend
    elif mode == "full":
        resolved_n = num_qubits if num_qubits is not None else 100
        resolved_chis = chis if chis is not None else (16, 32, 64)
        resolved_shots = shots if shots is not None else 2048
        effective_req_backend = backend
    else:
        raise ValueError(f"Unsupported mode {mode!r}. Expected 'smoke' or 'full'.")

    problem = build_portfolio_mps_problem(num_qubits=resolved_n, seed=seed)
    ordering, orig_bw, reordered_bw = compute_low_bandwidth_ordering(
        problem.num_qubits,
        problem.edges,
        method=ordering_method,
    )
    reordered_ising = permute_ising(problem.ising, ordering)
    raw_circuit = build_bf_dcqo_circuit_ir(
        reordered_ising,
        include_counterdiabatic=True,
        cost_gamma=0.48,
        mixer_beta=0.32,
    )
    reordered_circuit = cancel_algebraic_gates(raw_circuit)

    existing_rows: list[dict[str, Any]] = _load_existing_runs(output_json) if resume else []
    completed_by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    for row in existing_rows:
        if all(k in row for k in ("num_qubits", "chi", "backend")):
            completed_by_key[_row_resume_key(row)] = row

    provenance = _collect_provenance(
        device_id=device_id,
        utility_available=(problem.source == "pravaha_q.domain.utility_portfolio_100q"),
    )

    bw_ratio = round(orig_bw / max(reordered_bw, 1), 4) if orig_bw > 0 else 1.0
    problem_meta = {
        "num_qubits": int(problem.num_qubits),
        "num_edges": int(len(problem.edges)),
        "target_cardinality": int(problem.target_cardinality),
        "risk_aversion": float(problem.risk_aversion),
        "topology": str(problem.topology),
        "source": str(problem.source),
        "ordering_method": str(ordering_method),
        "original_max_bandwidth": int(orig_bw),
        "reordered_max_bandwidth": int(reordered_bw),
        "bandwidth_reduction_ratio": float(bw_ratio),
        "seed": int(seed),
    }

    newly_executed = 0
    skipped_resumed = 0

    def _build_payload() -> dict[str, Any]:
        ordered_rows = sorted(
            completed_by_key.values(),
            key=lambda r: (int(r["num_qubits"]), int(r["chi"]), str(r["backend"])),
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "provenance": provenance,
            "problem": problem_meta,
            "execution_stats": {
                "total_wall_clock_s": round(time.perf_counter() - suite_t0, 6),
                "newly_executed_runs": int(newly_executed),
                "skipped_resumed_runs": int(skipped_resumed),
                "total_runs": int(len(ordered_rows)),
            },
            "chi_runs": ordered_rows,
        }

    for chi in resolved_chis:
        resolved_backend_name = _resolve_effective_backend_name(
            effective_req_backend, chi=chi, device_id=device_id
        )
        key = (int(problem.num_qubits), int(chi), resolved_backend_name)
        if resume and key in completed_by_key:
            skipped_resumed += 1
            continue

        row = run_single_chi_benchmark(
            problem,
            reordered_circuit,
            ordering,
            chi=chi,
            shots=resolved_shots,
            seed=seed,
            backend=effective_req_backend,
            dtype=dtype,
            device_id=device_id,
        )
        completed_by_key[_row_resume_key(row)] = row
        newly_executed += 1
        # Checkpoint immediately after every chi run
        _atomic_write_json(output_json, _build_payload())

    final_payload = _build_payload()
    _atomic_write_json(output_json, final_payload)
    return final_payload


def _parse_int_csv(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return tuple(int(p) for p in parts) if parts else None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "PravahaQ 100-Qubit Hardware-Native Sparse MPS Portfolio Benchmark CLI "
            "(Tyrone Tesla T4 CuPy + Xeon NumPy)."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help="Execution mode: smoke (N=16, chi=8, CPU <3s) or full (N=100, chi=16,32,64).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy", "cupy"),
        default="auto",
        help="Array backend for MPSSimulator (default: auto; smoke defaults to numpy).",
    )
    parser.add_argument(
        "--dtype",
        choices=("complex128", "complex64"),
        default="complex128",
        help="Complex tensor precision (default: complex128).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index when using CuPy (default: 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for problem generation and MPS sampling (default: 42).",
    )
    parser.add_argument(
        "--num-qubits",
        type=int,
        default=None,
        help="Optional override for asset/qubit count N.",
    )
    parser.add_argument(
        "--chis",
        type=str,
        default=None,
        help="Optional comma-separated bond-dimension sweep override (e.g. 16,32,64).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        help="Optional override for MPS conditional sampling shots.",
    )
    parser.add_argument(
        "--ordering",
        choices=("rcm", "bfs", "natural"),
        default="rcm",
        help="1D MPS qubit ordering strategy (default: rcm).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Output JSON artifact path.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed (N, chi, backend) rows present in --output-json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    payload = run_benchmark_suite(
        mode=args.mode,
        backend=args.backend,
        dtype=args.dtype,
        device_id=int(args.device),
        seed=int(args.seed),
        num_qubits=args.num_qubits,
        chis=_parse_int_csv(args.chis),
        shots=args.shots,
        ordering_method=args.ordering,
        output_json=args.output_json,
        resume=bool(args.resume),
    )

    stats = payload["execution_stats"]
    prob = payload["problem"]
    prov = payload["provenance"]
    print(
        f"[+] PravahaQ 100Q Sparse MPS Portfolio ({payload['mode']}) completed in "
        f"{stats['total_wall_clock_s']:.3f}s "
        f"(new={stats['newly_executed_runs']}, skipped={stats['skipped_resumed_runs']}, "
        f"total={stats['total_runs']})"
    )
    print(
        f"    Graph      : N={prob['num_qubits']} | |E|={prob['num_edges']} | "
        f"bandwidth {prob['original_max_bandwidth']} -> {prob['reordered_max_bandwidth']} "
        f"({prob['ordering_method']}, {prob['bandwidth_reduction_ratio']:.2f}x)"
    )
    print(
        f"    Provenance : git={prov['git_commit']} ({prov['git_branch']}) | "
        f"gpu={prov['gpu_model']} | source={prob['source']}"
    )
    print(f"    Artifact   : {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
