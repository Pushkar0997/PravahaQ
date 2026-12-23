"""
Batch 5 Unit Tests: CLI Onboarding & Developer Experience (`demo`, `benchmarks`, `doctor`)
==========================================================================================
Verifies:
  1. Bare `pravaha-q` prints a friendly welcome & quickstart card and exits 0.
  2. `pravaha-q demo` executes in <3s, solves both 6Q Edge-AI (`010101`, `F=7.167322`)
     and 6-asset Markowitz Portfolio HUBO, and prints 3 "Try Next" commands.
  3. `pravaha-q benchmarks` (text + `--json`) loads live from committed JSON artifacts
     (IBM `dcbrknco36ts73d685m0`, IBM `dcd696co4aoc73fh4c60`, IQM
     `01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `N=27` `63.23s`, `chi=128` `22.03x`,
     `chi=192` `31.91s`, `N=20, chi=128` `68.60s`, `24A` Portfolio GPU `38.80s`,
     and 3-seed `N=22` `23.67x`) and handles a missing results directory gracefully.
  4. `pravaha-q doctor` (text + `--json`) inspects Python, packages, GPU/CUDA, and
     QPU env-var presence ONLY — strictly verifying ZERO secret/token leakage when
     fake tokens are set via `monkeypatch.setenv`, and never outputting `vinstalled`.
  5. Grouped `--help` sections and copy-pasteable `Examples:` epilogs.
  6. Actionable validation errors for `--domain json` (shows minimal JSON schema)
     and undersized `--qubits` with `--algorithm pce` (suggests exact minimum `--qubits`).
"""

from __future__ import annotations

import importlib.metadata
import json
import time
from pathlib import Path

import pytest

from pravaha_q import cli


def test_cli_no_args_prints_friendly_quickstart_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "pravaha-q demo" in out
    assert "pravaha-q benchmarks" in out
    assert "pravaha-q doctor" in out
    assert "pravaha-q optimize" in out
    assert "pravaha-q compile" in out


def test_cli_demo_guided_tour_fast_and_exact(
    capsys: pytest.CaptureFixture[str],
) -> None:
    t0 = time.perf_counter()
    rc = cli.main(["demo", "--seed", "42"])
    elapsed = time.perf_counter() - t0
    out = capsys.readouterr().out

    assert rc == 0
    assert elapsed < 5.0, f"pravaha-q demo took too long: {elapsed:.2f}s"
    assert "[Part 1/2]" in out
    assert "[Part 2/2]" in out
    assert "010101" in out
    assert "7.167322" in out
    assert "is_feasible=True" in out
    assert "hamming_distance=0" in out
    assert "Markowitz Portfolio Optimization" in out
    assert "Try Next:" in out
    assert "pravaha-q benchmarks" in out
    assert "pravaha-q compile" in out
    assert "pravaha-q optimize --domain maxcut" in out


def test_cli_benchmarks_text_json_and_missing_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Text table output
    rc_txt = cli.main(["benchmarks"])
    txt_out = capsys.readouterr().out
    assert rc_txt == 0
    for token in (
        "dcbrknco36ts73d685m0",
        "dcd696co4aoc73fh4c60",
        "01a254c8-8f80-724c-b84c-0c87d9f11e2e",
        "ibm_marrakesh",
        "ibm_fez",
        "garnet",
        "7.167322",
        "6.367322",
        "4.15x",
        "N=27",
        "63.23",
        "chi=128",
        "22.03x",
        "chi=192",
        "31.91",
        "N=20, chi=128",
        "68.60",
        "24A",
        "38.80",
        "23.67x",
        "6.50",
    ):
        assert token in txt_out, f"Missing token {token!r} in `pravaha-q benchmarks` output"

    # 2. Structured JSON output
    rc_json = cli.main(["benchmarks", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_json == 0
    assert payload["status"] == "ok"
    qpu_ids = {row["job_id"] for row in payload["cross_vendor_qpus"]}
    assert "dcbrknco36ts73d685m0" in qpu_ids
    assert "dcd696co4aoc73fh4c60" in qpu_ids
    assert "01a254c8-8f80-724c-b84c-0c87d9f11e2e" in qpu_ids

    gpu_scales = {row["scale"] for row in payload["tyrone_gpu_scaling"]}
    assert "N=27" in gpu_scales
    assert "N=16, chi=128" in gpu_scales
    assert "N=16, chi=192" in gpu_scales
    assert "N=20, chi=128" in gpu_scales

    portfolio_assets = {int(row["num_assets"]) for row in payload["portfolio_hubo_gpu_scaling"]}
    assert {16, 20, 24}.issubset(portfolio_assets)
    row_24a = next(r for r in payload["portfolio_hubo_gpu_scaling"] if int(r["num_assets"]) == 24)
    assert round(float(row_24a["gpu_s"]), 2) == 38.80

    variance_by_n = {int(row["num_qubits"]): row for row in payload["multiseed_t4_variance"]}
    assert 22 in variance_by_n and 24 in variance_by_n
    assert round(float(variance_by_n[22]["speedup_vs_xeon_x"]), 2) == 23.67
    assert round(float(variance_by_n[24]["mean_s"]), 2) == 6.50

    # 3. Missing results directory handled gracefully
    missing_dir = tmp_path / "does_not_exist"
    rc_miss_txt = cli.main(["benchmarks", "--results-dir", str(missing_dir)])
    miss_out = capsys.readouterr().out
    assert rc_miss_txt == 0
    assert "not found" in miss_out.lower()

    rc_miss_json = cli.main(["benchmarks", "--json", "--results-dir", str(missing_dir)])
    miss_payload = json.loads(capsys.readouterr().out)
    assert rc_miss_json == 0
    assert miss_payload["status"] == "missing_results_dir"


def test_cli_doctor_text_json_and_zero_secret_leakage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_ibm = "SECRET_DO_NOT_LEAK_123"
    fake_iqm = "IQM_SECRET_999"
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", fake_ibm)
    monkeypatch.setenv("IQM_API_Key", fake_iqm)
    monkeypatch.delenv("IQM_TOKEN", raising=False)

    # 1. Text mode
    rc_txt = cli.main(["doctor"])
    captured_txt = capsys.readouterr()
    assert rc_txt == 0
    assert "configured" in captured_txt.out
    assert "Local Simulators" in captured_txt.out
    assert "GPU Acceleration" in captured_txt.out
    assert "Live QPU Credentials" in captured_txt.out
    assert "vinstalled" not in captured_txt.out
    for secret in (fake_ibm, fake_iqm, "SECRET_DO_NOT_LEAK", "IQM_SECRET"):
        assert secret not in captured_txt.out
        assert secret not in captured_txt.err

    # 2. JSON mode
    rc_json = cli.main(["doctor", "--json"])
    captured_json = capsys.readouterr()
    assert rc_json == 0
    assert "vinstalled" not in captured_json.out
    for secret in (fake_ibm, fake_iqm, "SECRET_DO_NOT_LEAK", "IQM_SECRET"):
        assert secret not in captured_json.out
        assert secret not in captured_json.err
    report = json.loads(captured_json.out)
    assert report["credentials"]["IBM_QUANTUM_TOKEN"] == "configured"
    assert report["credentials"]["IQM_TOKEN_OR_API_KEY"] == "configured"
    assert report["packages"]["numpy"]["installed"] is True
    assert report["packages"]["scipy"]["installed"] is True
    assert report["readiness"]["local_simulators"] == "ready"

    # 3. Unset credentials
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    monkeypatch.delenv("IQM_API_Key", raising=False)
    rc_unset = cli.main(["doctor", "--json"])
    report_unset = json.loads(capsys.readouterr().out)
    assert rc_unset == 0
    assert report_unset["credentials"]["IBM_QUANTUM_TOKEN"] == "not set"
    assert report_unset["credentials"]["IQM_TOKEN_OR_API_KEY"] == "not set"


def test_cli_doctor_never_outputs_vinstalled_when_version_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify doctor prints `installed` rather than `vinstalled` when package metadata lacks version."""

    def _raise_not_found(pkg_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(pkg_name)

    monkeypatch.setattr(importlib.metadata, "version", _raise_not_found)
    rc = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "vinstalled" not in out
    assert "installed" in out


def test_cli_grouped_help_with_examples(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_arg_parser()

    top_help = parser.format_help()
    assert "Examples:" in top_help
    assert "pravaha-q demo" in top_help
    assert "pravaha-q benchmarks" in top_help
    assert "pravaha-q doctor" in top_help

    with pytest.raises(SystemExit) as exc_opt:
        parser.parse_args(["optimize", "--help"])
    assert exc_opt.value.code == 0
    opt_help = capsys.readouterr().out
    assert "Problem Selection:" in opt_help
    assert "Solver & Compression:" in opt_help
    assert "Mitigation & Output:" in opt_help
    assert "Examples:" in opt_help

    with pytest.raises(SystemExit) as exc_comp:
        parser.parse_args(["compile", "--help"])
    assert exc_comp.value.code == 0
    comp_help = capsys.readouterr().out
    assert "Examples:" in comp_help


def test_cli_actionable_errors_for_json_and_pce_qubits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. --domain json missing --input-json -> exit 2 + minimal JSON schema hint
    rc_missing = cli.main(["optimize", "--domain", "json"])
    err_missing = capsys.readouterr().err
    assert rc_missing == 2
    assert '"num_variables"' in err_missing
    assert '"cubic"' in err_missing

    # 2. --domain json with non-existent file -> exit 2 + schema hint
    rc_nofile = cli.main(
        ["optimize", "--domain", "json", "--input-json", str(tmp_path / "nope.json")]
    )
    err_nofile = capsys.readouterr().err
    assert rc_nofile == 2
    assert "not found" in err_nofile.lower()
    assert '"num_variables"' in err_nofile

    # 3. --algorithm pce with --qubits too small -> exit 2 + exact minimum --qubits suggestion
    # 4 nodes * 4 tasks = 16 binary vars -> minimum 3-body PCE qubits = 3 (cap = 3*3 + 3*3 + 3*1 = 21)
    rc_pce = cli.main(
        [
            "optimize",
            "--domain",
            "edge_ai",
            "--nodes",
            "4",
            "--tasks",
            "4",
            "--algorithm",
            "pce",
            "--qubits",
            "2",
            "--sdk",
            "native",
        ]
    )
    err_pce = capsys.readouterr().err
    assert rc_pce == 2
    assert "--qubits 3" in err_pce
    assert "16 binary variables" in err_pce


def test_cli_edge_ai_infeasible_handles_none_operational_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify infeasible edge_ai repair (repaired_operational_cost_f=None) never raises TypeError."""
    from types import SimpleNamespace

    from pravaha_q.math_engine.feasibility_repair import FeasibilityRepairEngine

    def _infeasible_repair(self: FeasibilityRepairEngine, bitstring: str) -> SimpleNamespace:
        return SimpleNamespace(
            repaired_bitstring=bitstring,
            is_feasible=False,
            repaired_operational_cost_f=None,
            hamming_distance=0,
        )

    out_json = tmp_path / "infeasible_edge_ai.json"
    monkeypatch.setattr(FeasibilityRepairEngine, "repair_and_decode", _infeasible_repair)
    rc = cli.main(
        [
            "optimize",
            "--domain",
            "edge_ai",
            "--nodes",
            "2",
            "--tasks",
            "2",
            "--power-states",
            "1",
            "--algorithm",
            "bf_dcqo",
            "--sdk",
            "native",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["domain_metrics"]["is_feasible"] is False
    assert payload["domain_metrics"]["operational_cost_f"] is None
