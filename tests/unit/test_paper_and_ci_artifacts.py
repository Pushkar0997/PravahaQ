"""
Unit tests for Paper, CI Artifacts, Data Truth, and API Security:
  1. All 3 `.github/workflows/*.yml` files are non-empty, valid YAML, and define
     valid triggers (`on`), `jobs`, and `steps`.
  2. Live-JSON figure generators (`Fig 5`, `Fig 7`, `Fig 8`, `Fig 9`) read committed
     JSON artifacts and write non-empty `.pdf` & `.png` files into `tmp_path`
     without dirtying tracked `paper/figures/`.
  3. Key empirical metrics cited in `paper/main.tex` match committed Tyrone and
     2026-12-10 live QPU / GPU artifacts, with zero stale unsourced claims.
  4. `experiments/results/paper_tables.tex` has zero unescaped `_` in text cells
     and zero stale `-23.148` rows.
  5. `paper/build_paper_and_figures.py` contains none of the purged hardcoded
     synthetic arrays.
  6. `api/main.py` does not combine wildcard `allow_origins=["*"]` with
     `allow_credentials=True`.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
TYRONE_DIR = REPO_ROOT / "experiments" / "results" / "tyrone_runs"
PAPER_TEX = REPO_ROOT / "paper" / "main.tex"
PAPER_TABLES_TEX = REPO_ROOT / "experiments" / "results" / "paper_tables.tex"
PAPER_BUILDER_PY = REPO_ROOT / "paper" / "build_paper_and_figures.py"
API_MAIN_PY = REPO_ROOT / "api" / "main.py"


def _load_paper_builder_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_paper_and_figures_test", PAPER_BUILDER_PY
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_github_workflows_are_valid_nonempty_yaml() -> None:
    """Verify all 3 GitHub Actions workflows parse cleanly and contain on/jobs/steps."""
    expected_workflows = (
        "ci-verification-matrix.yml",
        "benchmark-regression-guard.yml",
        "latex-paper-compiler.yml",
    )
    for filename in expected_workflows:
        wf_path = WORKFLOWS_DIR / filename
        assert wf_path.exists(), f"Missing workflow file: {wf_path}"
        raw = wf_path.read_text(encoding="utf-8")
        assert len(raw.strip()) > 100, f"Workflow file appears empty: {filename}"

        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict), f"Workflow did not parse to mapping: {filename}"
        # PyYAML 1.1 parses bare `on:` key as boolean True
        assert "on" in parsed or True in parsed, f"Missing `on` trigger in {filename}"
        assert "jobs" in parsed and isinstance(parsed["jobs"], dict) and parsed["jobs"], (
            f"Missing `jobs` in {filename}"
        )
        for job_name, job_cfg in parsed["jobs"].items():
            assert isinstance(job_cfg, dict), f"Invalid job `{job_name}` in {filename}"
            steps = job_cfg.get("steps")
            assert isinstance(steps, list) and len(steps) >= 3, (
                f"Expected >= 3 steps in `{job_name}` of {filename}"
            )


def test_generate_fig9_writes_live_artifacts_to_tmp_dir(tmp_path: Path) -> None:
    """Verify Figure 9 builds cleanly from live Tyrone JSONs into tmp_path."""
    builder = _load_paper_builder_module()
    fig = builder.generate_fig9_tyrone_gpu_and_qem(output_dir=tmp_path)
    try:
        assert len(fig.axes) == 2
        pdf_path = tmp_path / "fig9_tyrone_t4_gpu_scaling_and_hardware_qem.pdf"
        png_path = tmp_path / "fig9_tyrone_t4_gpu_scaling_and_hardware_qem.png"
        assert pdf_path.exists() and pdf_path.stat().st_size > 5000
        assert png_path.exists() and png_path.stat().st_size > 10000
    finally:
        plt.close(fig)


def test_generate_live_figs_5_7_8_write_artifacts_to_tmp_dir(tmp_path: Path) -> None:
    """Verify live-JSON Figures 5, 7, and 8 build cleanly into tmp_path."""
    builder = _load_paper_builder_module()
    checks = (
        (
            builder.generate_fig5_multiseed_ablation,
            "fig5_multiseed_operational_cost_ablation",
        ),
        (
            builder.generate_fig7_portfolio_mps_and_multiseed_gpu,
            "fig7_portfolio_hubo_mps_n20_and_t4_variance",
        ),
        (
            builder.generate_fig8_ibm_fez_10q_validator_postselection,
            "fig8_ibm_fez_10q_enrichment_and_postselection",
        ),
    )
    for fn, stem in checks:
        fig = fn(output_dir=tmp_path)
        try:
            assert len(fig.axes) >= 2
            pdf_path = tmp_path / f"{stem}.pdf"
            png_path = tmp_path / f"{stem}.png"
            assert pdf_path.exists() and pdf_path.stat().st_size > 5000
            assert png_path.exists() and png_path.stat().st_size > 10000
        finally:
            plt.close(fig)


def test_paper_main_tex_metrics_match_committed_tyrone_json() -> None:
    """Cross-check numbers cited in paper/main.tex against committed Tyrone JSONs."""
    summary = json.loads((TYRONE_DIR / "summary.json").read_text(encoding="utf-8"))
    high_n = json.loads(
        (TYRONE_DIR / "high_n_bfdcqo_scaling.json").read_text(encoding="utf-8")
    )
    tex = PAPER_TEX.read_text(encoding="utf-8")

    # 1. Verify N=22 CPU vs T4 c64 timings and 10.41x speedup
    rows_n22 = [r for r in high_n["results"] if int(r["num_qubits"]) == 22]
    cpu_n22_s = (
        next(
            float(r["elapsed_ms"])
            for r in rows_n22
            if r["backend"] == "numpy" and r["dtype"] == "complex128"
        )
        / 1000.0
    )
    gpu_c64_n22_s = (
        next(
            float(r["elapsed_ms"])
            for r in rows_n22
            if r["backend"] == "cupy" and r["dtype"] == "complex64"
        )
        / 1000.0
    )
    speedup_n22 = cpu_n22_s / gpu_c64_n22_s

    assert f"{speedup_n22:.2f}" == "10.41"
    assert f"{gpu_c64_n22_s:.2f}" == "3.32"
    assert f"{cpu_n22_s:.2f}" == "34.57"

    # 2. Verify N=16 crossover speedup (2.09x)
    bf_n16 = [
        r
        for r in summary["summary"]["gpu_scaling"]
        if r["engine"] == "bf_dcqo_engine" and int(r["num_qubits"]) == 16
    ]
    cpu_n16 = next(float(r["elapsed_ms"]) for r in bf_n16 if r["backend_active"] == "numpy")
    gpu_n16 = next(
        float(r["elapsed_ms"])
        for r in bf_n16
        if r["backend_active"] == "cupy" and r["dtype"] == "complex64"
    )
    speedup_n16 = cpu_n16 / gpu_n16
    assert f"{speedup_n16:.2f}" == "2.09"

    # 3. Verify ZNE 73.1% bias reduction at p_2q=0.001 and ideal <H> = 17.023
    qem_001 = next(
        r
        for r in summary["summary"]["noise_qem"]
        if abs(float(r["error_rate_2q"]) - 0.001) < 1e-6
        and abs(float(r["cvar_alpha"]) - 0.25) < 1e-6
    )
    assert f"{float(qem_001['zne_error_reduction_pct']):.1f}" == "73.1"
    assert f"{float(qem_001['ideal_expectation']):.3f}" == "17.023"

    # 4. Verify 100.0% repaired feasibility invariant across all ablation rows
    for row in summary["summary"]["ablation"]:
        assert float(row["repaired_feasibility_pct"]) == 100.0

    # 5. Verify paper/main.tex references fig9 and all computed empirical figures
    for token in (
        "fig9_tyrone_t4_gpu_scaling_and_hardware_qem.pdf",
        "10.41",
        "73.1",
        "3.32",
        "34.57",
        "2.09",
        "17.023",
    ):
        assert token in tex, f"Expected verified metric/reference `{token}` in paper/main.tex"


def test_paper_tables_tex_escaped_and_truthful() -> None:
    """Verify paper_tables.tex has zero unescaped underscores in text cells and no -23.148."""
    raw = PAPER_TABLES_TEX.read_text(encoding="utf-8")
    assert "-23.148" not in raw, "Stale fabricated -23.148 row still present in paper_tables.tex"

    # Strip \label{...} and inline math ($...$) before checking for unescaped underscores.
    stripped = re.sub(r"\\label\{[^}]*\}", "", raw)
    stripped = re.sub(r"\$[^$]*\$", "", stripped)
    unescaped = re.findall(r"(?<!\\)_", stripped)
    assert not unescaped, f"Found unescaped underscore(s) in paper_tables.tex: {unescaped}"


def test_paper_main_tex_has_2026_12_10_metrics_and_no_stale_claims() -> None:
    """Verify paper/main.tex cites 2026-12-10 live metrics and drops unsourced synthetic claims."""
    tex = PAPER_TEX.read_text(encoding="utf-8")
    for required in ("dcd696co4aoc73fh4c60", "4.15", "37.0", "38.80", "68.60", "23.67"):
        assert required in tex, f"Missing 2026-12-10 verified metric `{required}` in paper/main.tex"

    for forbidden in (
        r"20\text{--}35\%",
        "AR > 0.94",
        r"AR \ge 0.985",
        r"8.75\times\text{--}50\times",
    ):
        assert forbidden not in tex, (
            f"Stale unsourced claim `{forbidden}` still present in paper/main.tex"
        )


def test_paper_builder_contains_no_purged_synthetic_arrays() -> None:
    """Verify build_paper_and_figures.py has purged all hardcoded synthetic figure arrays."""
    src = PAPER_BUILDER_PY.read_text(encoding="utf-8")
    for forbidden in ("0.946", "0.924", "-23.148", "0.992, 0.988"):
        assert forbidden not in src, (
            f"Purged synthetic constant `{forbidden}` still present in build_paper_and_figures.py"
        )


def test_api_cors_disallows_wildcard_with_credentials() -> None:
    """Verify api/main.py does not combine wildcard allow_origins=['*'] with allow_credentials=True."""
    src = API_MAIN_PY.read_text(encoding="utf-8")
    assert 'allow_origins=["*"]' not in src
    assert "allow_origins=['*']" not in src
    assert "allow_credentials=False" in src
    assert not (
        "allow_origins" in src
        and '"*"' in src.split("CORSMiddleware", 1)[-1].split(")", 1)[0]
        and "allow_credentials=True" in src
    )
