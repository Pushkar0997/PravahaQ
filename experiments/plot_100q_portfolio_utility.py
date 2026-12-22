"""Live-JSON 100-Qubit Portfolio Utility Figure Generator & Portable Benchmark Exporter.

Reads empirical `pravahaq.utility_100q_portfolio.v1` JSON artifacts verbatim (zero
hardcoded results) to produce:
1. Publication-grade 2-panel figure (`fig11_ibm_100q_portfolio_utility.png` at 300 DPI
   and `.pdf`) in the PravahaQ Deep Teal / Slate / Amber / Crimson palette.
2. Portable `viniyoq.hardware_benchmark.v1` JSON ready for direct import into
   ViniyoQ and PramitiQ.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# PravahaQ locked scientific color palette (zero purple/violet/indigo hexes)
TEAL = "#0F766E"
SLATE = "#0F172A"
AMBER = "#D97706"
CRIMSON = "#BE123C"
ALABASTER = "#FAFAFA"
MUTED_SLATE = "#475569"
GRID_SLATE = "#CBD5E1"

EXPECTED_SCHEMA_VERSION = "pravahaq.utility_100q_portfolio.v1"
PORTABLE_SCHEMA_VERSION = "viniyoq.hardware_benchmark.v1"
FIGURE_STEM = "fig11_ibm_100q_portfolio_utility"


def _load_json(path: Path) -> dict[str, Any]:
    """Load and parse a UTF-8 JSON object from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Artifact file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _validate_utility_artifact(artifact: dict[str, Any]) -> None:
    """Validate required fields of a `pravahaq.utility_100q_portfolio.v1` payload."""
    schema_version = artifact.get("schema_version")
    if schema_version != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version '{schema_version}'; "
            f"expected '{EXPECTED_SCHEMA_VERSION}'."
        )

    required_top = (
        "timestamp_utc",
        "execution_mode",
        "is_fallback",
        "backend_name",
        "num_qubits",
        "budget_k",
        "seed",
        "hardware_metrics",
        "iterations",
        "classical_baselines",
    )
    missing = [key for key in required_top if key not in artifact]
    if missing:
        raise ValueError(f"Artifact missing required top-level keys: {missing}")

    iterations = artifact["iterations"]
    if not isinstance(iterations, list) or len(iterations) == 0:
        raise ValueError("Artifact 'iterations' must be a non-empty list.")


def _extract_mps_surrogate(
    artifact: dict[str, Any],
    mps_artifact_path: Path | None,
) -> dict[str, Any] | None:
    """Resolve optional MPS surrogate runs from external path or embedded block."""
    if mps_artifact_path is not None:
        mps_raw = _load_json(mps_artifact_path)
        if "mps_surrogate" in mps_raw and isinstance(mps_raw["mps_surrogate"], dict):
            return mps_raw["mps_surrogate"]
        if "chi_runs" in mps_raw and isinstance(mps_raw["chi_runs"], list):
            return mps_raw
        raise ValueError(
            f"MPS artifact {mps_artifact_path} must contain 'chi_runs' or 'mps_surrogate'."
        )

    embedded = artifact.get("mps_surrogate")
    if isinstance(embedded, dict) and isinstance(embedded.get("chi_runs"), list):
        return embedded
    return None


def _mps_best_repaired(run: dict[str, Any]) -> float:
    """Resolve repaired best objective key across v1 MPS schema aliases."""
    if "best_repaired_objective" in run and run["best_repaired_objective"] is not None:
        return float(run["best_repaired_objective"])
    if "repaired_best_objective" in run and run["repaired_best_objective"] is not None:
        return float(run["repaired_best_objective"])
    return float(run["best_objective"])


def _select_best_mps_run(mps_surrogate: dict[str, Any] | None) -> dict[str, Any] | None:
    """Select the highest-bond-dimension (chi) run from an MPS surrogate block."""
    if not mps_surrogate:
        return None
    chi_runs = mps_surrogate.get("chi_runs")
    if not isinstance(chi_runs, list) or not chi_runs:
        return None
    return max(chi_runs, key=lambda run: int(run["chi"]))


def _safe_gap_metrics(quantum_val: float, baseline_val: float) -> dict[str, float | None]:
    """Compute honest absolute difference, ratio, and percentage delta vs baseline."""
    abs_diff = quantum_val - baseline_val
    if abs(baseline_val) < 1e-12:
        return {
            "abs_diff": round(abs_diff, 8),
            "ratio_quantum_to_baseline": None,
            "pct_diff_vs_baseline": None,
        }
    ratio = quantum_val / baseline_val
    pct_diff = ((quantum_val - baseline_val) / abs(baseline_val)) * 100.0
    return {
        "abs_diff": round(abs_diff, 8),
        "ratio_quantum_to_baseline": round(ratio, 6),
        "pct_diff_vs_baseline": round(pct_diff, 4),
    }


def generate_100q_utility_figure(
    artifact_path: Path,
    output_dir: Path,
    mps_artifact_path: Path | None = None,
) -> Figure:
    """Render the 2-panel 100Q Portfolio Utility figure (.png @ 300 DPI + .pdf).

    Panel (a): Live 100Q IBM Heron r2 Bias-Field Convergence (raw & repaired
        CVaR-10% and Mean objective + raw_mean_cardinality trajectory toward budget_k).
    Panel (b): Honest Full-Covariance Benchmark Comparison (Uniform Random vs
        Live 100Q IBM Heron r2 iter 0/iter 1 Repaired vs Greedy vs Simulated
        Annealing vs HiGHS Linearized MILP, plus optional T4 MPS bar).
    """
    artifact_path = Path(artifact_path)
    output_dir = Path(output_dir)
    artifact = _load_json(artifact_path)
    _validate_utility_artifact(artifact)
    mps_surrogate = _extract_mps_surrogate(artifact, mps_artifact_path)
    best_mps = _select_best_mps_run(mps_surrogate)

    iterations = sorted(artifact["iterations"], key=lambda row: int(row["iteration"]))
    backend_name = str(artifact["backend_name"])
    num_qubits = int(artifact["num_qubits"])
    budget_k = int(artifact["budget_k"])
    hw = artifact["hardware_metrics"]
    median_2q = float(hw["median_2q_error"])
    baselines = artifact["classical_baselines"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": MUTED_SLATE,
            "axes.linewidth": 0.9,
            "figure.facecolor": ALABASTER,
            "axes.facecolor": "#FFFFFF",
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15.4, 5.6),
        gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.68},
    )
    fig.patch.set_facecolor(ALABASTER)

    # ------------------------------------------------------------------
    # Panel (a): Bias-Field Convergence & Cardinality Trajectory
    # ------------------------------------------------------------------
    x_pos = np.arange(len(iterations), dtype=float)
    iter_labels = [
        f"Iter {int(it['iteration'])}\n({int(it['shots'])} shots)"
        for it in iterations
    ]

    raw_cvar = [float(it["raw_cvar10_objective"]) for it in iterations]
    raw_mean = [float(it["raw_mean_objective"]) for it in iterations]
    rep_cvar = [float(it["repaired_cvar10_objective"]) for it in iterations]
    rep_mean = [float(it["repaired_mean_objective"]) for it in iterations]
    raw_card = [float(it["raw_mean_cardinality"]) for it in iterations]

    bar_w = 0.17
    offsets = (-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w)
    series_spec = [
        (offsets[0], raw_mean, CRIMSON, 0.45, "Raw Mean Obj."),
        (offsets[1], raw_cvar, CRIMSON, 0.88, "Raw CVaR-10%"),
        (offsets[2], rep_mean, TEAL, 0.45, "Repaired Mean Obj."),
        (offsets[3], rep_cvar, TEAL, 0.92, "Repaired CVaR-10%"),
    ]

    all_obj_vals = raw_cvar + raw_mean + rep_cvar + rep_mean
    obj_min = min(all_obj_vals + [0.0])
    obj_max = max(all_obj_vals + [0.0])
    obj_span = max(obj_max - obj_min, 1e-6)

    for dx, vals, color, alpha, label in series_spec:
        bars = ax1.bar(
            x_pos + dx,
            vals,
            width=bar_w * 0.92,
            color=color,
            alpha=alpha,
            edgecolor=SLATE,
            linewidth=0.6,
            label=label,
            zorder=3,
        )
        for bar, val in zip(bars, vals, strict=True):
            y_text = val + (0.025 * obj_span if val >= 0 else -0.025 * obj_span)
            va = "bottom" if val >= 0 else "top"
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_text,
                f"{val:.3f}",
                ha="center",
                va=va,
                fontsize=7.3,
                color=SLATE,
                fontweight="bold",
                bbox={"facecolor": "#FFFFFF", "alpha": 0.85, "edgecolor": "none", "pad": 0.8},
                zorder=5,
            )

    ax1.axhline(0.0, color=MUTED_SLATE, linewidth=0.8, zorder=2)
    ax1.set_ylim(obj_min - 0.18 * obj_span, obj_max + 0.28 * obj_span)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(iter_labels, fontsize=8.8, color=SLATE, fontweight="bold")
    ax1.set_ylabel("Full-Covariance Portfolio Objective", fontsize=9.2, color=SLATE, fontweight="bold")
    ax1.set_title(
        f"(a) Live {num_qubits}Q {backend_name} Bias-Field Convergence",
        fontsize=10.4,
        fontweight="bold",
        color=SLATE,
        pad=12,
    )
    ax1.grid(axis="y", color=GRID_SLATE, linestyle="--", linewidth=0.6, alpha=0.65, zorder=1)
    ax1.spines["top"].set_visible(False)

    # Twin axis for raw_mean_cardinality trajectory toward budget_k
    ax1_r = ax1.twinx()
    ax1_r.plot(
        x_pos,
        raw_card,
        marker="o",
        markersize=7.0,
        linewidth=2.2,
        color=AMBER,
        label="Raw Mean Cardinality",
        zorder=6,
    )
    ax1_r.axhline(
        budget_k,
        color=SLATE,
        linestyle=":",
        linewidth=1.5,
        label=f"Target Budget K = {budget_k}",
        zorder=4,
    )

    card_min = min(raw_card + [float(budget_k)])
    card_max = max(raw_card + [float(budget_k)])
    card_span = max(card_max - card_min, 2.0)
    ax1_r.set_ylim(max(0.0, card_min - 0.65 * card_span), card_max + 0.45 * card_span)
    ax1_r.set_ylabel("Raw Sampled Cardinality (# Assets)", fontsize=9.0, color=AMBER, fontweight="bold")
    ax1_r.tick_params(axis="y", colors=AMBER, labelsize=8.5)
    ax1_r.spines["top"].set_visible(False)

    for xi, c_val in zip(x_pos, raw_card, strict=True):
        below = c_val < float(budget_k)
        ax1_r.annotate(
            f"k={c_val:.2f}",
            xy=(xi, c_val),
            xytext=(14, -22) if below else (0, 10),
            textcoords="offset points",
            ha="left" if below else "center",
            va="top" if below else "bottom",
            fontsize=8.0,
            fontweight="bold",
            color=AMBER,
            arrowprops={"arrowstyle": "-", "color": AMBER, "lw": 0.8} if below else None,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEB", "edgecolor": AMBER, "lw": 0.9},
            zorder=7,
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID_SLATE,
        fontsize=7.6,
    )

    # ------------------------------------------------------------------
    # Panel (b): Honest Full-Covariance Benchmark Comparison
    # ------------------------------------------------------------------
    bench_entries: list[tuple[str, float, str]] = [
        (
            "Uniform Random\n(Repaired Mean)",
            float(baselines["uniform_random"]["repaired_mean_objective"]),
            MUTED_SLATE,
        ),
        (
            "Uniform Random\n(Repaired Best)",
            float(baselines["uniform_random"]["repaired_best_objective"]),
            "#64748B",
        ),
    ]

    for idx, it in enumerate(iterations):
        it_num = int(it["iteration"])
        tag = "Pure CD" if it_num == 0 else "Bias-Field"
        bar_color = AMBER if idx == 0 and len(iterations) > 1 else TEAL
        bench_entries.append(
            (
                f"{num_qubits}Q {backend_name}\nIter {it_num} ({tag}, Rep. Best)",
                float(it["repaired_best_objective"]),
                bar_color,
            )
        )

    if best_mps is not None:
        mps_chi = int(best_mps["chi"])
        mps_backend = str(best_mps.get("backend", "T4 MPS"))
        bench_entries.append(
            (
                f"{num_qubits}Q {mps_backend}\n(MPS chi={mps_chi}, Rep. Best)",
                _mps_best_repaired(best_mps),
                "#0D9488",
            )
        )

    bench_entries.extend(
        [
            (
                "Greedy\n(Return / Vol)",
                float(baselines["greedy_return_to_vol"]["objective_value"]),
                SLATE,
            ),
            (
                "Simulated Annealing\n(Full Covariance)",
                float(baselines["simulated_annealing"]["best_objective"]),
                CRIMSON,
            ),
            (
                "HiGHS Linearized\nMILP Baseline",
                float(baselines["highs_linearized_milp"]["objective_value"]),
                "#334155",
            ),
        ]
    )

    b_labels = [entry[0] for entry in bench_entries]
    b_vals = [entry[1] for entry in bench_entries]
    b_colors = [entry[2] for entry in bench_entries]
    y_pos = np.arange(len(bench_entries), dtype=float)

    bars_b = ax2.barh(
        y_pos,
        b_vals,
        height=0.62,
        color=b_colors,
        edgecolor=SLATE,
        linewidth=0.65,
        zorder=3,
    )

    b_min = min(b_vals + [0.0])
    b_max = max(b_vals + [0.0])
    b_span = max(b_max - b_min, 1e-6)
    ax2.set_xlim(b_min - 0.24 * b_span, b_max + 0.24 * b_span)
    ax2.axvline(0.0, color=MUTED_SLATE, linewidth=0.85, zorder=2)

    for bar, val in zip(bars_b, b_vals, strict=True):
        x_text = val + (0.025 * b_span if val >= 0 else -0.025 * b_span)
        ha = "left" if val >= 0 else "right"
        ax2.text(
            x_text,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=SLATE,
            zorder=5,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(b_labels, fontsize=8.2, color=SLATE, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Full-Covariance Objective Value (Honest Comparison)", fontsize=9.2, color=SLATE, fontweight="bold")
    ax2.set_title(
        f"(b) Honest Full-Covariance Benchmark Comparison (N={num_qubits}, K={budget_k})",
        fontsize=10.4,
        fontweight="bold",
        color=SLATE,
        pad=12,
    )
    ax2.grid(axis="x", color=GRID_SLATE, linestyle="--", linewidth=0.6, alpha=0.65, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Provenance suptitle + footer
    job_summary = ", ".join(
        f"iter {int(it['iteration'])}={it['job_id']}" for it in iterations
    )
    fig.suptitle(
        f"PravahaQ {num_qubits}-Qubit Portfolio Utility — {backend_name} "
        f"(median 2Q err={median_2q:.4g}, edges={int(hw['native_edge_count'])}, "
        f"triads={int(hw['native_triad_count'])})",
        fontsize=11.4,
        fontweight="bold",
        color=SLATE,
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        f"Provenance: {artifact_path.name} | mode={artifact['execution_mode']} | "
        f"is_fallback={artifact['is_fallback']} | seed={artifact['seed']} | Jobs: {job_summary}",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=MUTED_SLATE,
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.23, wspace=0.68)

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{FIGURE_STEM}.png"
    pdf_path = output_dir / f"{FIGURE_STEM}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=ALABASTER)
    fig.savefig(pdf_path, bbox_inches="tight", facecolor=ALABASTER)
    return fig


def export_portable_viniyoq_pramitiq_benchmark(
    artifact_path: Path,
    output_path: Path,
    mps_artifact_path: Path | None = None,
) -> Path:
    """Export a clean `viniyoq.hardware_benchmark.v1` JSON for ViniyoQ & PramitiQ."""
    artifact_path = Path(artifact_path)
    output_path = Path(output_path)
    artifact = _load_json(artifact_path)
    _validate_utility_artifact(artifact)
    mps_surrogate = _extract_mps_surrogate(artifact, mps_artifact_path)
    best_mps = _select_best_mps_run(mps_surrogate)

    iterations = sorted(artifact["iterations"], key=lambda row: int(row["iteration"]))
    baselines = artifact["classical_baselines"]
    budget_k = int(artifact["budget_k"])

    first_iter = iterations[0]
    last_iter = iterations[-1]
    quantum_obj = float(last_iter["repaired_best_objective"])

    sa_best = float(baselines["simulated_annealing"]["best_objective"])
    highs_obj = float(baselines["highs_linearized_milp"]["objective_value"])
    greedy_obj = float(baselines["greedy_return_to_vol"]["objective_value"])
    unif_mean = float(baselines["uniform_random"]["repaired_mean_objective"])
    unif_best = float(baselines["uniform_random"]["repaired_best_objective"])

    card_err_start = abs(float(first_iter["raw_mean_cardinality"]) - budget_k)
    card_err_end = abs(float(last_iter["raw_mean_cardinality"]) - budget_k)

    portable_payload: dict[str, Any] = {
        "schema_version": PORTABLE_SCHEMA_VERSION,
        "source_schema_version": str(artifact["schema_version"]),
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "compatible_consumers": ["ViniyoQ", "PramitiQ"],
        "provenance": {
            "source_artifact_file": artifact_path.name,
            "timestamp_utc": str(artifact["timestamp_utc"]),
            "execution_mode": str(artifact["execution_mode"]),
            "is_fallback": bool(artifact["is_fallback"]),
            "backend_name": str(artifact["backend_name"]),
            "num_qubits": int(artifact["num_qubits"]),
            "budget_k": budget_k,
            "seed": int(artifact["seed"]),
            "job_ids": [str(it["job_id"]) for it in iterations],
            "hardware_metrics": {
                "median_2q_error": float(artifact["hardware_metrics"]["median_2q_error"]),
                "native_edge_count": int(artifact["hardware_metrics"]["native_edge_count"]),
                "native_triad_count": int(artifact["hardware_metrics"]["native_triad_count"]),
            },
        },
        "iterations": iterations,
        "classical_baselines": baselines,
        "honest_gap_analysis": {
            "evaluated_iteration": int(last_iter["iteration"]),
            "evaluated_job_id": str(last_iter["job_id"]),
            "repaired_best_objective": quantum_obj,
            "repaired_best_sharpe": float(last_iter["repaired_best_sharpe"]),
            "cardinality_convergence": {
                "budget_k": budget_k,
                "iter_first_raw_mean_cardinality": float(first_iter["raw_mean_cardinality"]),
                "iter_last_raw_mean_cardinality": float(last_iter["raw_mean_cardinality"]),
                "abs_error_reduction_toward_k": round(card_err_start - card_err_end, 6),
            },
            "vs_simulated_annealing": _safe_gap_metrics(quantum_obj, sa_best),
            "vs_highs_linearized_milp": _safe_gap_metrics(quantum_obj, highs_obj),
            "vs_greedy_return_to_vol": _safe_gap_metrics(quantum_obj, greedy_obj),
            "vs_uniform_random_mean": _safe_gap_metrics(quantum_obj, unif_mean),
            "vs_uniform_random_best": _safe_gap_metrics(quantum_obj, unif_best),
        },
        "mps_surrogate": mps_surrogate,
        "mps_summary": (
            {
                "max_chi": int(best_mps["chi"]),
                "backend": str(best_mps["backend"]),
                "best_repaired_objective": _mps_best_repaired(best_mps),
                "vs_quantum_evaluated": _safe_gap_metrics(
                    quantum_obj, _mps_best_repaired(best_mps)
                ),
            }
            if best_mps is not None
            else None
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(portable_payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Fig. 11 (100Q Portfolio Utility) and optional portable "
            "ViniyoQ/PramitiQ benchmark JSON from a live pravahaq.utility_100q_portfolio.v1 artifact."
        )
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        required=True,
        help="Path to a pravahaq.utility_100q_portfolio.v1 JSON artifact.",
    )
    parser.add_argument(
        "--mps-artifact",
        type=Path,
        default=None,
        help="Optional path to a 100Q MPS surrogate JSON artifact.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures"),
        help="Directory for fig11_ibm_100q_portfolio_utility.{png,pdf}.",
    )
    parser.add_argument(
        "--export-portable",
        type=Path,
        default=None,
        help="Optional output path for viniyoq.hardware_benchmark.v1 portable JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    fig = generate_100q_utility_figure(
        artifact_path=args.artifact,
        output_dir=args.output_dir,
        mps_artifact_path=args.mps_artifact,
    )
    plt.close(fig)

    if args.export_portable is not None:
        export_portable_viniyoq_pramitiq_benchmark(
            artifact_path=args.artifact,
            output_path=args.export_portable,
            mps_artifact_path=args.mps_artifact,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
