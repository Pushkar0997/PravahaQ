"""
PravahaQ / ViniyoQ / PramitiQ — Live 100Q & Full-Chip 156Q S&P-500 Frontier Figure Builder
===========================================================================================
Reads a committed `pravahaq.frontier_sp500_cvar_qaoa_156q.v1` JSON artifact verbatim
(zero hardcoded synthetic data) and renders a publication-grade 2-panel figure:
  - Panel (a): Monotonic Live Silicon Convergence (Iter 0 -> Iter 3) of Full-Covariance
    CVaR-BF-DCQO on BOTH 100Q and Full-Chip 156Q `ibm_kingston` (raw penalized CVaR-10%
    drop -76.1% / -80.9% and raw exact-K enrichment 101.2x / 16,026x vs Uniform Random).
  - Panel (b): 100-Asset Real S&P-500 Head-to-Head Full-Covariance Comparison:
    Live 100Q QAOA p=1 vs. Uniform Random vs. Live 100Q CVaR-BF-DCQO (Iter 0 -> Iter 2/3)
    vs. Honest Classical HiGHS / Simulated Annealing baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
SLATE = "#0F172A"
MUTED = "#475569"
AMBER = "#D97706"
CRIMSON = "#BE123C"
ALABASTER = "#FAFAFA"
GRID = "#CBD5E1"


def build_fig12(artifact_path: Path, output_dir: Path) -> Path:
    data: dict[str, Any] = json.loads(artifact_path.read_text(encoding="utf-8"))
    e100 = data["experiment_100q"]
    e156 = data["experiment_156q_full_chip"]
    backend = str(data["backend_name"])
    err2q = float(data["median_2q_error"]) * 100.0

    it100 = e100["cvar_bf_dcqo_iterations"]
    it156 = e156["cvar_bf_dcqo_iterations"]
    qaoa100 = e100["qaoa_p1_baseline"]
    bl100 = e100["classical_baselines"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.9,
            "figure.facecolor": ALABASTER,
            "axes.facecolor": "#FFFFFF",
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 0.48}
    )
    fig.patch.set_facecolor(ALABASTER)

    # ------------------------------------------------------------------
    # Panel (a): Monotonic Live Silicon CVaR-10% Convergence (100Q & 156Q)
    # ------------------------------------------------------------------
    xs = np.arange(len(it100), dtype=float)
    cvar100 = [float(r["raw_cvar10_penalized_objective"]) for r in it100]
    cvar156 = [float(r["raw_cvar10_penalized_objective"]) for r in it156]
    # Normalize to Iter 0 = 100% so both 100Q and 156Q convergence curves read cleanly together
    norm100 = [100.0 * v / cvar100[0] for v in cvar100]
    norm156 = [100.0 * v / cvar156[0] for v in cvar156]

    ax1.plot(
        xs,
        norm100,
        marker="o",
        markersize=7.5,
        linewidth=2.4,
        color=TEAL,
        label=f"100Q S&P-500 (K=35, depth 43–44): {cvar100[0]:.2f} → {cvar100[-1]:.2f} (-{100*(1-cvar100[-1]/cvar100[0]):.1f}%)",
        zorder=5,
    )
    ax1.plot(
        xs,
        norm156,
        marker="s",
        markersize=7.5,
        linewidth=2.4,
        color=AMBER,
        label=f"Full-Chip 156Q S&P-500 (K=50, depth 43–49): {cvar156[0]:.2f} → {cvar156[-1]:.2f} (-{100*(1-cvar156[-1]/cvar156[0]):.1f}%)",
        zorder=5,
    )

    # Annotate exact raw values & peak exact-K enrichments cleanly without collisions
    for x, n100, v100 in zip(xs, norm100, cvar100, strict=True):
        ax1.annotate(
            f"{v100:.2f}",
            xy=(x, n100),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=TEAL,
        )
    for x, n156, v156 in zip(xs, norm156, cvar156, strict=True):
        offset_y = -15 if x > 0 else -16
        ax1.annotate(
            f"{v156:.2f}",
            xy=(x, n156),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=AMBER,
        )

    peak100_enr = max(float(r["raw_exact_k_enrichment_vs_random"]) for r in it100)
    peak156_enr = max(float(r["raw_exact_k_enrichment_vs_random"]) for r in it156)
    peak100_rate = max(float(r["raw_exact_k_rate_pct"]) for r in it100)
    peak156_rate = max(float(r["raw_exact_k_rate_pct"]) for r in it156)

    ax1.text(
        0.97,
        0.58,
        (
            f"Peak Raw Exact-K Hits (0 Repair):\n"
            f"• 100Q: {peak100_rate:.2f}% ({peak100_enr:,.1f}× vs. random)\n"
            f"• 156Q: {peak156_rate:.2f}% ({peak156_enr:,.0f}× vs. random)\n"
            f"• Live 100Q QAOA p=1: {float(qaoa100['raw_exact_k_rate_pct']):.3f}% ({float(qaoa100['raw_exact_k_enrichment_vs_random']):.2f}×)"
        ),
        transform=ax1.transAxes,
        ha="right",
        va="center",
        fontsize=8.1,
        color=SLATE,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F0FDFA", "edgecolor": TEAL, "lw": 1.0},
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"Iter {i}\n(4,096 sh)" for i in range(len(it100))], fontsize=8.8, color=SLATE)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Normalized Raw Penalized CVaR-10% (Iter 0 = 100%)", fontsize=9.0, color=SLATE, fontweight="bold")
    ax1.set_title(
        f"(a) Live {backend} Convergence: 100Q & Full-Chip 156Q",
        fontsize=10.5,
        fontweight="bold",
        color=SLATE,
        pad=11,
    )
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor=GRID)

    # ------------------------------------------------------------------
    # Panel (b): 100-Asset Real S&P-500 Head-to-Head Full-Covariance Comparison
    # ------------------------------------------------------------------
    best_cvar_it = min(it100, key=lambda r: float(r["repaired_best_objective"]))
    last_cvar_it = it100[-1]

    entries = [
        ("Live 100Q QAOA p=1\n(Repaired Mean)", float(qaoa100["repaired_mean_objective"]), "#94A3B8"),
        ("Uniform Random (4,096)\n(Repaired Mean)", float(bl100["uniform_random"]["repaired_mean_objective"]), "#64748B"),
        (
            f"Live 100Q CVaR-BF-DCQO\n(Iter {last_cvar_it['iteration']} Repaired Mean)",
            float(last_cvar_it["repaired_mean_objective"]),
            TEAL_LIGHT,
        ),
        ("Uniform Random (4,096)\n(Repaired Best)", float(bl100["uniform_random"]["repaired_best_objective"]), "#475569"),
        ("Live 100Q QAOA p=1\n(Repaired Best)", float(qaoa100["repaired_best_objective"]), AMBER),
        (
            f"Live 100Q CVaR-BF-DCQO\n(Iter {best_cvar_it['iteration']} Best · Sharpe {best_cvar_it['repaired_best_sharpe']:.2f})",
            float(best_cvar_it["repaired_best_objective"]),
            TEAL,
        ),
        ("Classical HiGHS & SA\n(Full 100×100 S&P-500 Exact)", float(bl100["simulated_annealing"]["best_objective"]), CRIMSON),
    ]

    labels = [e[0] for e in entries]
    vals = [e[1] for e in entries]
    colors = [e[2] for e in entries]
    y_pos = np.arange(len(entries))

    bars = ax2.barh(y_pos, vals, color=colors, edgecolor=SLATE, linewidth=0.65, height=0.62, zorder=3)
    ax2.axvline(0.0, color=SLATE, linewidth=0.9, zorder=4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.2, color=SLATE)
    ax2.invert_yaxis()

    x_min = min(vals) - 0.65
    x_max = max(vals) + 0.72
    ax2.set_xlim(x_min, x_max)

    for bar, val in zip(bars, vals, strict=True):
        if val >= 0:
            ax2.text(
                val + 0.06,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:+.4f}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                color=SLATE,
            )
        else:
            ax2.text(
                val - 0.06,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:+.4f}",
                va="center",
                ha="right",
                fontsize=8.2,
                fontweight="bold",
                color=CRIMSON if val < -0.1 else TEAL,
            )

    ax2.set_xlabel("Full-Covariance S&P-500 Objective F(x) — Lower is Better", fontsize=9.0, color=SLATE, fontweight="bold")
    ax2.set_title(
        "(b) Real 100-Stock S&P-500: QAOA vs. CVaR-BF-DCQO vs. Classical",
        fontsize=10.5,
        fontweight="bold",
        color=SLATE,
        pad=11,
    )
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.6, alpha=0.7, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"PravahaQ Real S&P-500 Utility Benchmark — Live {backend} (156Q Heron r2, {err2q:.3f}% 2Q err, XY4 DD + Pauli Twirling)",
        fontsize=11.4,
        fontweight="bold",
        color=SLATE,
        y=0.985,
    )
    fig.text(
        0.5,
        0.015,
        (
            f"Provenance: {artifact_path.name} | 100Q QAOA={qaoa100['job_id']} | "
            f"100Q CVaR iters={it100[0]['job_id']}..{it100[-1]['job_id']} | "
            f"156Q Full-Chip iters={it156[0]['job_id']}..{it156[-1]['job_id']}"
        ),
        ha="center",
        fontsize=7.6,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.14)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_png = output_dir / "fig12_ibm_kingston_sp500_100q_156q_cvar_vs_qaoa.png"
    fig.savefig(out_png, dpi=300, facecolor=ALABASTER)
    plt.close(fig)
    return out_png


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    out = build_fig12(args.artifact, args.output_dir)
    print(f"[+] Saved Fig 12 -> {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
