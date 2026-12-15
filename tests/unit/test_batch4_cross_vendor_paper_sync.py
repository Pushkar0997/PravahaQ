"""
Unit Tests for Batch 4 Task 2 — Cross-Vendor IBM + IQM QPU & N=27 / chi=192 Sync
================================================================================
Verifies:
  1. `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=tmp_path)` reads live
     from committed IQM Garnet & Batch 3 Tyrone GPU stretch JSONs and writes non-empty
     `.pdf` & `.png` outputs into `tmp_path` without dirtying tracked `paper/figures/`.
  2. `paper/main.tex` contains exact cross-vendor QPU job IDs, transpiled depth/2Q counts,
     N=27 and chi=192 stretch numbers, and corrected Usuki (2026) / Sciorilli (2025)
     citations (zero `2609.10665` typo).
  3. `frontend/src/data/verifiedHardwareBenchmarks.ts` matches committed IQM Garnet and
     `batch3_gpu_stretch.json` artifacts verbatim.
  4. All edited frontend files contain zero forbidden purple/violet/indigo hexes or hype copy.
  5. `README.md` syncs the 2026-12-10 live QPU/GPU artifacts, CLI onboarding commands,
     and honest notebook labeling.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_BUILDER_PATH = REPO_ROOT / "paper" / "build_paper_and_figures.py"
MAIN_TEX_PATH = REPO_ROOT / "paper" / "main.tex"
README_PATH = REPO_ROOT / "README.md"
IBM_QPU_JSON = (
    REPO_ROOT
    / "experiments"
    / "results"
    / "qpu_runs"
    / "qpu_smoke_least_busy_20261208T080557Z.json"
)
IQM_QPU_JSON = (
    REPO_ROOT
    / "experiments"
    / "results"
    / "qpu_runs"
    / "iqm_smoke_garnet_20261208T083351Z.json"
)
STRETCH_JSON = (
    REPO_ROOT
    / "experiments"
    / "results"
    / "tyrone_runs_batch2"
    / "batch3_gpu_stretch.json"
)
FRONTEND_BENCHMARKS_TS = (
    REPO_ROOT / "frontend" / "src" / "data" / "verifiedHardwareBenchmarks.ts"
)
FRONTEND_OWNED_FILES = (
    REPO_ROOT / "frontend" / "src" / "types" / "engine.ts",
    FRONTEND_BENCHMARKS_TS,
    REPO_ROOT / "frontend" / "src" / "App.tsx",
    REPO_ROOT / "frontend" / "src" / "styles" / "obsidian-design-system.css",
)


def _load_paper_builder() -> Any:
    spec = importlib.util.spec_from_file_location(
        "pravahaq_paper_builder_batch4", PAPER_BUILDER_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fig10_cross_vendor_and_stretch_generates_in_tmp_path(tmp_path: Path) -> None:
    """Verify upgraded Fig. 10 writes non-empty PDF/PNG into tmp_path cleanly."""
    builder = _load_paper_builder()
    fig = builder.generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=tmp_path)
    try:
        assert len(fig.axes) == 3
        pdf_out = tmp_path / "fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.pdf"
        png_out = tmp_path / "fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.png"
        assert pdf_out.exists() and pdf_out.stat().st_size > 10_000
        assert png_out.exists() and png_out.stat().st_size > 15_000
    finally:
        plt.close(fig)


def test_main_tex_cross_vendor_qpu_stretch_and_citations() -> None:
    """Verify paper/main.tex matches committed IQM, IBM, and Batch 3 GPU stretch JSONs."""
    ibm = json.loads(IBM_QPU_JSON.read_text(encoding="utf-8"))
    iqm = json.loads(IQM_QPU_JSON.read_text(encoding="utf-8"))
    stretch = json.loads(STRETCH_JSON.read_text(encoding="utf-8"))
    tex = MAIN_TEX_PATH.read_text(encoding="utf-8")

    by_name = {row["benchmark"]: row for row in stretch["results"]}
    chi192 = by_name["dense_mps_chi192"]
    n27 = by_name["bf_dcqo_n27"]

    assert iqm["job_id"] == "01a254c8-8f80-724c-b84c-0c87d9f11e2e"
    assert ibm["job_id"] == "dcbrknco36ts73d685m0"
    assert int(iqm["metadata"]["transpiled_depth"]) == 145
    assert int(iqm["metadata"]["transpiled_2q_gates"]) == 91
    assert f"{float(n27['elapsed_ms']) / 1000.0:.2f}" == "63.23"
    assert f"{float(chi192['elapsed_ms']) / 1000.0:.2f}" == "31.91"
    assert f"{float(chi192['truncation_error']):.4f}" == "0.4103"

    required_tokens = (
        "01a254c8-8f80-724c-b84c-0c87d9f11e2e",
        "dcbrknco36ts73d685m0",
        "garnet",
        "ibm\\_marrakesh",
        "145",
        "91",
        "241",
        "108",
        "63.23",
        "134.22",
        "31.91",
        "0.4103",
        "arXiv:2609.09718",
        "Sciorilli",
        "Nature Communications",
    )
    for token in required_tokens:
        assert token in tex, f"Missing expected Batch 4 token in paper/main.tex: {token}"

    assert "2609.10665" not in tex, "Stale arXiv:2609.10665 citation typo still present"


def test_frontend_verified_benchmarks_match_committed_artifacts() -> None:
    """Verify frontend verifiedHardwareBenchmarks.ts transcribes IQM and stretch JSONs verbatim."""
    ts_text = FRONTEND_BENCHMARKS_TS.read_text(encoding="utf-8")

    required_ts_tokens = (
        "01a254c8-8f80-724c-b84c-0c87d9f11e2e",
        "dcbrknco36ts73d685m0",
        "iqm_smoke_garnet_20261208T083351Z.json",
        "batch3_gpu_stretch.json",
        "transpiledDepth: 145",
        "transpiled2qGates: 91",
        "gpuC64Ms: 63233.2",
        "statevectorDim: 134217728",
        "gpuC64Ms: 31907.62",
        "truncationError: 0.410323",
        "vramMiB: 10327.09",
        "vramMiB: 8704.0",
    )
    for token in required_ts_tokens:
        assert token in ts_text, f"Missing verbatim artifact token in frontend TS: {token}"


def test_frontend_owned_files_have_zero_forbidden_indigo_purple_or_hype() -> None:
    """Enforce zero purple/violet/indigo hexes, blur-3xl, or hype copy in frontend files."""
    forbidden_color_tokens = (
        "#6366f1",
        "#8b5cf6",
        "#a855f7",
        "#4f46e5",
        "#4338ca",
        "#7c3aed",
        "blur-3xl",
        "rgba(79, 70, 229",
    )
    hype_pattern = re.compile(
        r"\b(Unlock|Supercharge|Revolutionize|Seamless|Next-gen AI|Game-changer)\b",
        re.IGNORECASE,
    )
    for fpath in FRONTEND_OWNED_FILES:
        content = fpath.read_text(encoding="utf-8")
        lowered = content.lower()
        for token in forbidden_color_tokens:
            assert token not in lowered, f"Forbidden token `{token}` found in {fpath.name}"
        match = hype_pattern.search(content)
        assert match is None, f"Forbidden hype copy `{match.group(0)}` found in {fpath.name}"


def test_readme_synced_with_2026_12_10_artifacts_and_cli_quickstart() -> None:
    """Verify README.md reflects 2026-12-10 live evidence, CLI commands, and honest notebook label."""
    readme = README_PATH.read_text(encoding="utf-8")
    for token in (
        "dcd696co4aoc73fh4c60",
        "ibm_fez",
        "4.15",
        "37.0%",
        "38.80",
        "68.60",
        "23.67",
        "pravaha-q demo",
        "pravaha-q benchmarks",
        "pravaha-q doctor",
        "12 Executable Quick-Demo Notebooks",
    ):
        assert token in readme, f"Missing expected README token: {token}"
    assert "12 Interactive Notebooks" not in readme
