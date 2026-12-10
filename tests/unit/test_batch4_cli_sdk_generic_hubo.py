"""
Batch 4 Unit Tests: Domain-Agnostic HUBO Builders, SDK, CLI & README Integrity
==============================================================================
Verifies:
  1. `generic_hubo.py`: Portfolio HUBO (Markowitz + slack-free unbalanced budget
     + 3-body cubic sector triads + evaluator), Max-Cut HUBO + evaluator, and
     strict-validated JSON HUBO loader.
  2. `PravahaClient`: `solve_ising`, `solve_hubo`, `optimize_portfolio`, and
     backward-compatible `optimize_cluster` across `bf_dcqo`, `pce`, `iqo_bnb`, `mps`.
  3. `pravaha_q.cli`: Every single CLI command documented in `README.md` executes
     cleanly with exit code 0, plus `--domain json` and error handling.
  4. `README.md`: Exact cross-vendor IBM + IQM job IDs, Tyrone GPU metrics,
     fixed citations (`arXiv:2609.09718` & Sciorilli *Nature Comm* 2025),
     zero stale hype strings, and zero broken local markdown links.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from pravaha_q import cli
from pravaha_q.domain.exceptions import HUBOCompilationError
from pravaha_q.domain.generic_hubo import (
    build_maxcut_hubo,
    build_portfolio_hubo,
    evaluate_maxcut_bitstring,
    evaluate_portfolio_bitstring,
    load_hubo_from_json,
)
from pravaha_q.math_engine.ising_spin_glass import hubo_to_ising
from pravaha_q.sdk.client import PravahaClient

ROOT_DIR = Path(__file__).resolve().parents[2]
README_PATH = ROOT_DIR / "README.md"


def test_build_portfolio_hubo_cubic_triads_and_evaluator() -> None:
    returns = [0.18, 0.14, 0.21, 0.11, 0.16]
    cov = np.eye(5) * 0.04 + 0.01
    triads = {(0, 1, 2): 0.35}

    inst = build_portfolio_hubo(
        expected_returns=returns,
        covariance_matrix=cov,
        budget_k=3,
        risk_aversion=0.5,
        penalty_lambda1=2.0,
        penalty_lambda2=4.0,
        cubic_sector_triads=triads,
    )
    assert inst.domain == "portfolio"
    assert inst.hubo.num_variables == 5
    assert inst.metadata["slack_qubits_added"] == 0
    assert (0, 1, 2) in inst.hubo.cubic
    assert pytest.approx(inst.hubo.cubic[(0, 1, 2)], abs=1e-12) == 0.35

    # Exact HUBO -> Ising equivalence across all 2^5 states
    ising = hubo_to_ising(inst.hubo)
    for idx in range(1 << 5):
        bstr = format(idx, "05b")
        assert pytest.approx(inst.hubo.evaluate(bstr), abs=1e-9) == ising.evaluate_bitstring(bstr)

    # Evaluator checks valid vs over-budget portfolios and cubic triad trigger
    ev_valid = evaluate_portfolio_bitstring(
        "11100", returns, cov, budget_k=3, risk_aversion=0.5, cubic_sector_triads=triads
    )
    assert ev_valid.is_valid is True
    assert ev_valid.selected_count == 3
    assert ev_valid.selected_assets == (0, 1, 2)
    assert pytest.approx(ev_valid.cubic_penalty_value, abs=1e-9) == 0.35

    ev_over = evaluate_portfolio_bitstring(
        "11110", returns, cov, budget_k=3, risk_aversion=0.5, cubic_sector_triads=triads
    )
    assert ev_over.is_valid is False
    assert ev_over.selected_count == 4


def test_build_maxcut_hubo_exact_equivalence() -> None:
    edges = [(0, 1, 1.5), (1, 2, 2.0), (2, 3, 1.0), (3, 0, 1.5), (0, 2, 0.5)]
    inst = build_maxcut_hubo(num_nodes=4, edges=edges)
    assert inst.domain == "maxcut"
    assert inst.hubo.num_variables == 4

    # For every partition, HUBO energy MUST equal -cut_weight
    for idx in range(1 << 4):
        bstr = format(idx, "04b")
        cut_w = evaluate_maxcut_bitstring(bstr, edges)
        assert pytest.approx(inst.hubo.evaluate(bstr), abs=1e-9) == -cut_w

    # Optimal bipartite cut on this graph is "0101" or "1010" (cut = 1.5+2.0+1.0+1.5 = 6.0)
    assert evaluate_maxcut_bitstring("0101", edges) == 6.0


def test_load_hubo_from_json_valid_and_strict_bounds(tmp_path: Path) -> None:
    payload = {
        "name": "DrugDock-4Q-Cubic",
        "num_variables": 4,
        "constant_offset": 1.25,
        "linear": {"0": -1.0, "3": 0.5},
        "quadratic": {"0,1": 2.0, "2,3": -0.75},
        "cubic": {"0,1,2": 1.5},
        "variable_labels": ["pose_a", "pose_b", "rot_1", "rot_2"],
    }
    json_file = tmp_path / "custom_hubo.json"
    json_file.write_text(json.dumps(payload), encoding="utf-8")

    inst = load_hubo_from_json(json_file)
    assert inst.name == "DrugDock-4Q-Cubic"
    assert inst.hubo.num_variables == 4
    # x = 1111 -> 1.25 - 1.0 + 0.5 + 2.0 - 0.75 + 1.5 = 3.5
    assert pytest.approx(inst.hubo.evaluate("1111"), abs=1e-12) == 3.5

    # Out-of-bounds index must raise HUBOCompilationError
    bad_bounds = {"num_variables": 3, "linear": {"5": 1.0}}
    with pytest.raises(HUBOCompilationError, match="out of bounds"):
        load_hubo_from_json(bad_bounds)

    # Malformed quadratic key must raise HUBOCompilationError
    bad_key = {"num_variables": 3, "quadratic": {"0": 1.0}}
    with pytest.raises(HUBOCompilationError, match="comma-separated"):
        load_hubo_from_json(bad_key)


def test_pravaha_client_generic_hubo_portfolio_and_backward_compat() -> None:
    client = PravahaClient(default_sdk="native")

    # 1. Backward-compatible optimize_cluster(num_nodes=2, num_tasks=3)
    cluster_res = client.optimize_cluster(num_nodes=2, num_tasks=3)
    assert len(cluster_res.best_bitstring) == 6

    # 2. Portfolio optimization via BF-DCQO and Multistage PCE
    returns = [0.18, 0.14, 0.21, 0.11, 0.16, 0.19]
    cov = [[0.04 if i == j else 0.01 for j in range(6)] for i in range(6)]
    port_bf = client.optimize_portfolio(
        expected_returns=returns,
        covariance_matrix=cov,
        budget_k=3,
        cubic_sector_triads={(0, 1, 2): 0.25},
        algorithm="bf_dcqo",
        sdk="native",
        seed=42,
    )
    assert len(port_bf.solver_result.best_bitstring) == 6
    assert port_bf.portfolio_metrics.budget_k == 3

    port_pce = client.optimize_portfolio(
        expected_returns=returns,
        covariance_matrix=cov,
        budget_k=3,
        algorithm="pce",
        sdk="native",
        num_qubits=3,
        seed=42,
    )
    assert len(port_pce.solver_result.best_bitstring) == 6

    # 3. solve_hubo across iqo_bnb and mps
    mc = build_maxcut_hubo(4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)])
    res_iqo = client.solve_hubo(mc.hubo, algorithm="iqo_bnb", seed=42)
    assert len(res_iqo.best_bitstring) == 4
    res_mps = client.solve_hubo(mc.hubo, algorithm="mps", shots=128, seed=42)
    assert len(res_mps.best_bitstring) == 4


def test_cli_every_readme_command_and_json_domain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "opt_result.json"

    # Every CLI command shown in README.md must exit 0
    readme_commands = [
        [
            "optimize",
            "--domain",
            "edge_ai",
            "--nodes",
            "2",
            "--tasks",
            "3",
            "--algorithm",
            "bf_dcqo",
            "--sdk",
            "qiskit",
            "--mitigation",
            "zne_cvar",
            "--json-out",
            str(out_json),
        ],
        [
            "optimize",
            "--domain",
            "portfolio",
            "--assets",
            "6",
            "--budget",
            "3",
            "--algorithm",
            "bf_dcqo",
            "--sdk",
            "native",
        ],
        [
            "compile",
            "--nodes",
            "2",
            "--tasks",
            "3",
            "--target",
            "openqasm3",
            "--topology",
            "heavy_hex",
        ],
        [
            "optimize",
            "--domain",
            "maxcut",
            "--nodes",
            "6",
            "--algorithm",
            "bf_dcqo",
            "--sdk",
            "native",
        ],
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
            "4",
            "--sdk",
            "native",
        ],
        [
            "compile",
            "--nodes",
            "2",
            "--tasks",
            "3",
            "--target",
            "cudaq",
            "--topology",
            "grid",
        ],
    ]

    for argv in readme_commands:
        rc = cli.main(argv)
        captured = capsys.readouterr()
        assert rc == 0, f"CLI failed for {argv}: {captured.err}"
        assert "[+]" in captured.out

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["domain"] == "edge_ai"
    assert saved["mitigation"]["mode"] == "zne_cvar"
    assert saved["domain_metrics"]["is_feasible"] is True

    # Custom JSON HUBO domain
    custom_file = tmp_path / "sample_hubo.json"
    custom_file.write_text(
        json.dumps(
            {
                "name": "CLI-Test-HUBO",
                "num_variables": 4,
                "linear": {"0": -1.0, "1": -1.0},
                "quadratic": {"0,1": 0.5},
                "cubic": {"0,1,2": 1.0},
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["optimize", "--domain", "json", "--input-json", str(custom_file), "--sdk", "native"]) == 0
    _ = capsys.readouterr()

    # Missing --input-json with --domain json returns 2
    assert cli.main(["optimize", "--domain", "json"]) == 2
    _ = capsys.readouterr()


def test_readme_evidence_citations_anti_hype_and_links() -> None:
    readme = README_PATH.read_text(encoding="utf-8")

    # Verified cross-vendor QPU job IDs & Tyrone GPU numbers
    for required in (
        "dcbrknco36ts73d685m0",
        "01a254c8-8f80-724c-b84c-0c87d9f11e2e",
        "ibm_marrakesh",
        "garnet",
        "7.167322",
        "63.23 s",
        "21.33×",
        "22.03×",
        "31.91 s",
        "67.720",
        "73.1%",
        "arXiv:2609.09718",
        "Nature Communications, 16, 476",
        "paper/main.tex",
    ):
        assert required in readme, f"Missing verified token in README.md: {required!r}"

    # Stale hype & broken citations MUST be absent
    for forbidden in (
        "2609.10665",
        "Why This Startup Exists",
        "Why PravahaQ Beats Legacy QAOA",
        "PravahaQ_Frontier_Research_Paper.pdf",
        "10x–40x faster",
        "Saves 40%–60%",
        "Up to 150+ Variables",
    ):
        assert forbidden not in readme, f"Forbidden stale/hype text found in README.md: {forbidden!r}"

    # Every local relative markdown link [label](target) must point to an existing file
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", readme):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target_path = ROOT_DIR / target.split("#", 1)[0]
        assert target_path.exists(), f"Broken local markdown link in README.md: {target}"
