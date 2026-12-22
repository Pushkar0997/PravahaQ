"""Unit tests for experiments/plot_100q_portfolio_utility.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "experiments" / "plot_100q_portfolio_utility.py"


def _load_plot_module():
    spec = importlib.util.spec_from_file_location("plot_100q_portfolio_utility", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_synthetic_artifact() -> dict[str, Any]:
    """Build a schema-valid synthetic fixture with distinctive sentinel values."""
    return {
        "schema_version": "pravahaq.utility_100q_portfolio.v1",
        "timestamp_utc": "2026-12-22T05:00:00Z",
        "execution_mode": "ibm_runtime_sampler_v2",
        "is_fallback": False,
        "backend_name": "ibm_synth_heron_r2",
        "num_qubits": 100,
        "budget_k": 14,
        "seed": 4242,
        "hardware_metrics": {
            "median_2q_error": 0.00387,
            "native_edge_count": 112,
            "native_triad_count": 47,
        },
        "iterations": [
            {
                "iteration": 0,
                "job_id": "synth-heron-job-iter0-7719aa",
                "shots": 1024,
                "transpiled_depth": 184,
                "transpiled_2q_gates": 318,
                "lagrange_mu": 0.425,
                "raw_mean_cardinality": 23.64,
                "raw_exact_k_rate_pct": 1.17,
                "raw_best_objective": -1.8421,
                "raw_mean_objective": -0.9134,
                "raw_cvar10_objective": -1.4912,
                "repaired_best_objective": -2.4187,
                "repaired_mean_objective": -2.0115,
                "repaired_cvar10_objective": -2.2943,
                "repaired_best_return": 0.1642,
                "repaired_best_vol": 0.1185,
                "repaired_best_sharpe": 1.3856,
                "mean_repair_hamming": 9.81,
                "elapsed_s": 14.22,
            },
            {
                "iteration": 1,
                "job_id": "synth-heron-job-iter1-8832bb",
                "shots": 1024,
                "transpiled_depth": 189,
                "transpiled_2q_gates": 324,
                "lagrange_mu": 0.615,
                "raw_mean_cardinality": 15.18,
                "raw_exact_k_rate_pct": 6.45,
                "raw_best_objective": -2.3519,
                "raw_mean_objective": -1.6288,
                "raw_cvar10_objective": -2.0844,
                "repaired_best_objective": -2.7641,
                "repaired_mean_objective": -2.3912,
                "repaired_cvar10_objective": -2.6318,
                "repaired_best_return": 0.1819,
                "repaired_best_vol": 0.1141,
                "repaired_best_sharpe": 1.5942,
                "mean_repair_hamming": 3.42,
                "elapsed_s": 15.07,
            },
        ],
        "classical_baselines": {
            "uniform_random": {
                "repaired_mean_objective": -1.7845,
                "repaired_best_objective": -2.2104,
            },
            "greedy_return_to_vol": {
                "objective_value": -2.6112,
                "sharpe_proxy": 1.4921,
            },
            "simulated_annealing": {
                "best_objective": -2.9315,
                "mean_objective": -2.8742,
                "sharpe_proxy": 1.6814,
                "elapsed_ms": 482.6,
            },
            "highs_linearized_milp": {
                "objective_value": -2.8490,
                "sharpe_proxy": 1.6305,
                "elapsed_ms": 91.4,
            },
        },
    }


def _make_synthetic_mps_artifact() -> dict[str, Any]:
    return {
        "chi_runs": [
            {
                "chi": 32,
                "backend": "Tesla T4 CuPy",
                "elapsed_s": 18.4,
                "vram_mib": 1120.5,
                "truncation_error": 1.42e-4,
                "best_repaired_objective": -2.6915,
            },
            {
                "chi": 64,
                "backend": "Tesla T4 CuPy",
                "elapsed_s": 44.9,
                "vram_mib": 2480.0,
                "truncation_error": 3.18e-5,
                "best_repaired_objective": -2.7984,
            },
        ]
    }


def test_generate_figure_and_portable_export_in_tmp_path(tmp_path: Path) -> None:
    mod = _load_plot_module()

    artifact = _make_synthetic_artifact()
    mps_artifact = _make_synthetic_mps_artifact()

    artifact_path = tmp_path / "synthetic_100q_artifact.json"
    mps_path = tmp_path / "synthetic_100q_mps.json"
    artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    mps_path.write_text(json.dumps(mps_artifact, indent=2), encoding="utf-8")

    out_dir = tmp_path / "figures"
    fig = mod.generate_100q_utility_figure(
        artifact_path=artifact_path,
        output_dir=out_dir,
        mps_artifact_path=mps_path,
    )
    plt.close(fig)

    png_path = out_dir / "fig11_ibm_100q_portfolio_utility.png"
    pdf_path = out_dir / "fig11_ibm_100q_portfolio_utility.pdf"

    assert png_path.exists()
    assert pdf_path.exists()
    assert png_path.stat().st_size > 15_000
    assert pdf_path.stat().st_size > 8_000
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert pdf_path.read_bytes().startswith(b"%PDF-")

    portable_path = tmp_path / "portable" / "viniyoq_100q_benchmark.json"
    returned_path = mod.export_portable_viniyoq_pramitiq_benchmark(
        artifact_path=artifact_path,
        output_path=portable_path,
        mps_artifact_path=mps_path,
    )
    assert returned_path == portable_path
    assert portable_path.exists()

    exported = json.loads(portable_path.read_text(encoding="utf-8"))
    assert exported["schema_version"] == "viniyoq.hardware_benchmark.v1"
    assert exported["source_schema_version"] == "pravahaq.utility_100q_portfolio.v1"
    assert exported["compatible_consumers"] == ["ViniyoQ", "PramitiQ"]
    assert exported["provenance"]["job_ids"] == [
        "synth-heron-job-iter0-7719aa",
        "synth-heron-job-iter1-8832bb",
    ]
    assert exported["provenance"]["backend_name"] == "ibm_synth_heron_r2"
    assert exported["provenance"]["num_qubits"] == 100
    assert exported["provenance"]["budget_k"] == 14

    gap = exported["honest_gap_analysis"]
    assert gap["evaluated_iteration"] == 1
    assert gap["repaired_best_objective"] == pytest.approx(-2.7641)
    assert gap["vs_simulated_annealing"]["ratio_quantum_to_baseline"] == pytest.approx(
        -2.7641 / -2.9315, rel=1e-5
    )
    assert gap["vs_highs_linearized_milp"]["ratio_quantum_to_baseline"] == pytest.approx(
        -2.7641 / -2.8490, rel=1e-5
    )
    assert gap["cardinality_convergence"]["abs_error_reduction_toward_k"] == pytest.approx(
        abs(23.64 - 14) - abs(15.18 - 14), rel=1e-5
    )
    assert exported["mps_summary"]["max_chi"] == 64
    assert exported["mps_summary"]["best_repaired_objective"] == pytest.approx(-2.7984)


def test_cli_entrypoint_without_mps(tmp_path: Path) -> None:
    mod = _load_plot_module()

    artifact_path = tmp_path / "cli_artifact.json"
    artifact_path.write_text(json.dumps(_make_synthetic_artifact()), encoding="utf-8")
    out_dir = tmp_path / "cli_figs"
    portable_path = tmp_path / "cli_portable.json"

    rc = mod.main(
        [
            "--artifact",
            str(artifact_path),
            "--output-dir",
            str(out_dir),
            "--export-portable",
            str(portable_path),
        ]
    )
    assert rc == 0
    assert (out_dir / "fig11_ibm_100q_portfolio_utility.png").stat().st_size > 15_000
    assert (out_dir / "fig11_ibm_100q_portfolio_utility.pdf").stat().st_size > 8_000
    exported = json.loads(portable_path.read_text(encoding="utf-8"))
    assert exported["mps_summary"] is None


def test_zero_hardcoded_fixture_values_in_plotter_source() -> None:
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    forbidden_sentinels = (
        "synth-heron-job-iter0-7719aa",
        "synth-heron-job-iter1-8832bb",
        "ibm_synth_heron_r2",
        "-2.7641",
        "-2.9315",
        "-2.8490",
        "23.64",
        "15.18",
        "0.00387",
        "4242",
    )
    for sentinel in forbidden_sentinels:
        assert sentinel not in source, f"Found hardcoded sentinel {sentinel!r} in plotter source"


def test_invalid_schema_raises_value_error(tmp_path: Path) -> None:
    mod = _load_plot_module()
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"schema_version": "wrong.v0"}), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported schema_version"):
        mod.generate_100q_utility_figure(bad_path, tmp_path / "out")
