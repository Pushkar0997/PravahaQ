"""Unit tests for the 100-qubit sparse heavy-hex MPS portfolio benchmark CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "experiments" / "run_tyrone_100q_mps_portfolio.py"


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_tyrone_100q_mps_portfolio", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_rcm_ordering_reduces_100q_heavy_hex_bandwidth() -> None:
    mod = _load_benchmark_module()
    edges = mod.build_heavy_hex_graph(100)
    assert len(edges) >= 100

    # Verify heavy-hex degree bound (degree <= 3) and full connectivity
    adj: dict[int, list[int]] = {i: [] for i in range(100)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    assert max(len(nbrs) for nbrs in adj.values()) <= 3

    visited: set[int] = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in visited:
                visited.add(nb)
                stack.append(nb)
    assert len(visited) == 100

    perm, orig_bw, reordered_bw = mod.compute_low_bandwidth_ordering(
        100, edges, method="rcm"
    )
    assert len(perm) == 100
    assert sorted(perm) == list(range(100))
    assert reordered_bw < 20, f"Expected RCM max_bandwidth < 20, got {reordered_bw}"
    assert reordered_bw < orig_bw, (
        f"Expected RCM to reduce bandwidth (orig={orig_bw}, rcm={reordered_bw})"
    )


def test_permuted_ising_preserves_exact_bitstring_energy() -> None:
    mod = _load_benchmark_module()
    problem = mod.build_portfolio_mps_problem(num_qubits=16, seed=7)
    perm, _, _ = mod.compute_low_bandwidth_ordering(
        problem.num_qubits, problem.edges, method="rcm"
    )
    reordered_ising = mod.permute_ising(problem.ising, perm)

    rng = np.random.default_rng(123)
    for _ in range(10):
        mps_bits = rng.integers(0, 2, size=problem.num_qubits)
        mps_bstr = "".join(str(int(b)) for b in mps_bits)
        orig_bits = mod._unpermute_bitstring(mps_bstr, perm)

        e_mps = reordered_ising.evaluate_bitstring(mps_bstr)
        e_orig = problem.ising.evaluate_bitstring(orig_bits)
        assert np.isclose(e_mps, e_orig, atol=1e-10)


def test_smoke_mode_end_to_end_schema_and_resume_idempotency(tmp_path: Path) -> None:
    mod = _load_benchmark_module()
    out_json = tmp_path / "tyrone_100q_mps_smoke.json"

    t0 = time.perf_counter()
    exit_code = mod.main(
        [
            "--mode",
            "smoke",
            "--backend",
            "numpy",
            "--output-json",
            str(out_json),
        ]
    )
    elapsed_cli = time.perf_counter() - t0

    assert exit_code == 0
    assert out_json.exists()
    assert elapsed_cli < 3.0, f"Smoke mode exceeded 3s budget: {elapsed_cli:.3f}s"

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "pravahaq.tyrone_100q_mps.v1"
    assert payload["mode"] == "smoke"
    assert isinstance(payload["timestamp_utc"], str)

    # Validate top-level sections
    for section in ("provenance", "problem", "execution_stats", "chi_runs"):
        assert section in payload

    assert payload["problem"]["num_qubits"] == 16
    assert payload["problem"]["reordered_max_bandwidth"] <= payload["problem"]["original_max_bandwidth"]
    assert payload["execution_stats"]["newly_executed_runs"] == 1
    assert payload["execution_stats"]["skipped_resumed_runs"] == 0
    assert payload["execution_stats"]["total_runs"] == 1

    chi_runs = payload["chi_runs"]
    assert isinstance(chi_runs, list) and len(chi_runs) == 1
    row = chi_runs[0]
    required_row_fields = (
        "num_qubits",
        "chi",
        "backend",
        "backend_requested",
        "dtype",
        "shots",
        "elapsed_s",
        "peak_vram_mib",
        "achieved_max_bond",
        "truncation_error",
        "swap_gate_count",
        "raw_mean_cardinality",
        "best_objective",
        "mean_objective",
        "repaired_best_objective",
        "repaired_mean_objective",
    )
    for field in required_row_fields:
        assert field in row, f"Missing required chi_runs field: {field}"

    assert row["num_qubits"] == 16
    assert row["chi"] == 8
    assert row["backend"] == "numpy"
    assert row["shots"] == 128
    assert row["peak_vram_mib"] == 0.0
    assert 1 <= row["achieved_max_bond"] <= 8
    assert row["truncation_error"] >= 0.0
    assert row["swap_gate_count"] >= 0
    assert 0.0 <= row["raw_mean_cardinality"] <= 16.0
    assert row["best_objective"] <= row["mean_objective"] + 1e-9

    # Verify --resume idempotency: second run skips already-completed (16, 8, numpy)
    exit_code_resume = mod.main(
        [
            "--mode",
            "smoke",
            "--backend",
            "numpy",
            "--output-json",
            str(out_json),
            "--resume",
        ]
    )
    assert exit_code_resume == 0

    resumed_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert resumed_payload["schema_version"] == "pravahaq.tyrone_100q_mps.v1"
    assert resumed_payload["execution_stats"]["newly_executed_runs"] == 0
    assert resumed_payload["execution_stats"]["skipped_resumed_runs"] == 1
    assert resumed_payload["execution_stats"]["total_runs"] == 1
    assert resumed_payload["chi_runs"] == chi_runs
