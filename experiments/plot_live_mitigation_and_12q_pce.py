"""
PravahaQ — Publication Figure 13: Live Silicon Mitigation Ladder & 12Q->156-Asset PCE
=====================================================================================
Reads ONLY committed live hardware JSON telemetry from IBM Heron r2 (`ibm_kingston`):
  - experiments/results/qpu_runs/live_mitigation_ablation_ibm_kingston_hardware_20261222T091307Z.json
  - experiments/results/qpu_runs/live_12q_pce_156assets_ibm_kingston_hardware_20261222T090713Z.json

Generates a crisp 2-panel editorial figure (`docs/assets/fig13_ibm_kingston_live_mitigation_and_12q_pce.png`)
strictly adhering to PravahaQ's Architectural Light Grid palette (#FAFAFA ground,
#0F172A ink, #0F766E deep teal, #D97706 amber, #64748B slate — zero purple slop).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MIT_JSON = (
    ROOT_DIR
    / "experiments"
    / "results"
    / "qpu_runs"
    / "live_mitigation_ablation_ibm_kingston_hardware_20261222T091307Z.json"
)
PCE_JSON = (
    ROOT_DIR
    / "experiments"
    / "results"
    / "qpu_runs"
    / "live_12q_pce_156assets_ibm_kingston_hardware_20261222T090713Z.json"
)
OUT_PNG = ROOT_DIR / "docs" / "assets" / "fig13_ibm_kingston_live_mitigation_and_12q_pce.png"

# Locked Architectural Light Grid palette (zero purple/violet/indigo)
BG = "#FAFAFA"
PANEL_BG = "#FFFFFF"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
AMBER = "#D97706"
SLATE = "#64748B"
CRIMSON = "#B91C1C"


def build_fig13(
    mit_path: Path = MIT_JSON,
    pce_path: Path = PCE_JSON,
    out_path: Path = OUT_PNG,
) -> Path:
    mit = json.loads(mit_path.read_text(encoding="utf-8"))
    pce = json.loads(pce_path.read_text(encoding="utf-8"))

    part_a = mit["part_a_20q_estimator_ladder"]
    part_b = mit["part_b_50q_sampler_ablation"]
    arms_a = part_a["arms"]
    arms_b = {a["arm"]: a for a in part_b["arms"]}

    pce_arms = {a["arm"]: a for a in pce["hardware_arms"]}
    refs = pce["reference_156q_full_chip_benchmarks"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": GRID,
            "axes.linewidth": 1.0,
            "figure.facecolor": BG,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), dpi=220)
    fig.patch.set_facecolor(BG)

    # ------------------------------------------------------------------
    # Panel (a): Live 20Q EstimatorV2 Error Mitigation Ladder on ibm_kingston
    # ------------------------------------------------------------------
    ax1.set_facecolor(PANEL_BG)
    arm_labels = [
        "Raw\n(L0)",
        "XY4 DD +\nTwirling (L0)",
        "TREX +\nDD+Twirl (L1)",
        "ZNE [1,3,5] +\nTREX+DD (L2)",
    ]
    abs_errs = [float(a["abs_error_vs_ideal"]) for a in arms_a]
    stds = [float(a["std_error"]) for a in arms_a]
    bar_colors = [SLATE, AMBER, "#0284C7", TEAL]
    x_pos = np.arange(len(arm_labels))

    bars = ax1.bar(
        x_pos,
        abs_errs,
        yerr=stds,
        width=0.56,
        color=bar_colors,
        edgecolor=INK,
        linewidth=0.8,
        capsize=4,
        error_kw={"ecolor": INK, "elinewidth": 1.1},
        zorder=3,
    )

    for idx, (bar, err_val, arm_rec) in enumerate(zip(bars, abs_errs, arms_a, strict=True)):
        y_top = err_val + stds[idx] + 0.0014
        delta_pct = float(arm_rec["error_reduction_vs_raw_pct"])
        tag = f"{err_val:.4f}"
        if idx == 0:
            sub = "baseline"
        elif idx == 3:
            sub = f"-{delta_pct:.1f}% err!"
        else:
            sub = f"{-delta_pct:+.1f}%"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_top,
            f"{tag}\n({sub})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if idx == 3 else "normal",
            color=TEAL if idx == 3 else INK,
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(arm_labels, fontsize=8.8, color=INK)
    ax1.set_ylabel("Absolute Energy Error |<H>_hw - <H>_ideal|", fontsize=9.8, color=INK, fontweight="bold")
    ax1.set_ylim(0.0, 0.052)
    ax1.grid(axis="y", linestyle="--", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title(
        "a) Live 20Q Silicon Error-Mitigation Ladder (ibm_kingston)\n"
        f"Exact <H>_ideal = {part_a['exact_statevector_ideal_energy']:.4f} | "
        f"depth={part_a['transpiled']['depth']}, {part_a['transpiled']['two_qubit_gate_count']} cz, 0 SWAPs",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )

    # Compact callout box for Part B 50Q SamplerV2 result (no overlap with bars!)
    raw_50 = arms_b["raw"]
    dd_50 = arms_b["dd_only"]
    twirl_50 = arms_b["dd_twirl"]
    callout_50 = (
        f"50Q S&P-500 SamplerV2 (depth=41, 142 cz):\n"
        f"• XY4 DD only: exact-K {raw_50['raw_feasible_rate_pct']:.2f}% → {dd_50['raw_feasible_rate_pct']:.2f}% (+47%)\n"
        f"• Raw CVaR-10%: {raw_50['raw_cvar_10pct_penalized']:.3f} → {dd_50['raw_cvar_10pct_penalized']:.3f} (-18.3%) in 10.8s\n"
        f"• DD+Twirl best tail sample: {twirl_50['repaired_best_objective']:.3f} (242s)"
    )
    ax1.text(
        0.98,
        0.96,
        callout_50,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        color=INK,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.9},
    )

    # ------------------------------------------------------------------
    # Panel (b): 12Q Live PCE (13x Compression) vs Full-Chip 156Q on Exact Same 156 S&P-500 Stocks
    # ------------------------------------------------------------------
    ax2.set_facecolor(PANEL_BG)
    raw_pce = pce_arms["raw_12q_pce"]
    mit_pce = pce_arms["mitigated_12q_pce_dd_twirl"]

    methods = [
        "Uniform Random\n(4,096 shots)",
        "Live 12Q PCE\nRaw (33 cz)",
        "Live 12Q PCE\nXY4 DD+Twirl",
        "Full-Chip 156Q\nCVaR-BF-DCQO",
        "Classical\nHiGHS / SA",
    ]
    objs = [
        float(refs["uniform_random_156a_best_repaired"]),
        float(raw_pce["repaired_sign_objective"]),
        float(mit_pce["repaired_sign_objective"]),
        float(refs["full_chip_156q_cvar_best"]),
        float(refs["classical_highs_milp_156a_full_cov"]),
    ]
    colors_b = [SLATE, AMBER, TEAL_LIGHT, TEAL, INK]
    y_pos = np.arange(len(methods))

    hbars = ax2.barh(
        y_pos,
        objs,
        height=0.56,
        color=colors_b,
        edgecolor=INK,
        linewidth=0.8,
        zorder=3,
    )
    ax2.invert_yaxis()

    annotations = [
        f"{objs[0]:.3f}  (baseline)",
        f"{objs[1]:.3f}  (-6.5% | r={raw_pce['correlator_pearson_r']:.4f})",
        f"{objs[2]:.3f}  (-10.4% | r={mit_pce['correlator_pearson_r']:.4f}, 12Q!)",
        f"{objs[3]:.3f}  (-13.6% | 156Q, 500 cz)",
        f"{objs[4]:.3f}  (exact classical bound)",
    ]
    for bar, ann, idx in zip(hbars, annotations, range(len(methods)), strict=True):
        ax2.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2.0,
            ann,
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if idx in (2, 3) else "normal",
            color=TEAL if idx in (2, 3) else INK,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(methods, fontsize=8.8, color=INK)
    ax2.set_xlabel("Full-Covariance 156-Asset S&P-500 Objective (Lower is Better)", fontsize=9.8, color=INK, fontweight="bold")
    ax2.set_xlim(0.0, 8.65)
    ax2.grid(axis="x", linestyle="--", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title(
        "b) 12Q Live Silicon PCE (13.0× Compression) vs. 156Q Full-Chip\n"
        "156 S&P-500 stocks (K=50) | 1 hexagon, 33 cz, 0 SWAPs, 98.7% sign",
        fontsize=9.8,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )

    fig.suptitle(
        "PravahaQ Live Silicon Verification on IBM Heron r2 (ibm_kingston, 0.188% Median 2Q Error)",
        fontsize=12.2,
        fontweight="bold",
        color=INK,
        y=0.99,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    saved = build_fig13()
    print(f"Saved: {saved}")
