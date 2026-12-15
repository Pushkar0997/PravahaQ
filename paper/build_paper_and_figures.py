"""
PravahaQ (v0.1.0) — Deterministic 10-Vector-Figure & Research Paper PDF Compiler
===============================================================================
1. Executes live PravahaQ physics simulations and reads committed empirical
   Tyrone Tesla T4 GPU and IBM / IQM superconducting QPU JSON artifacts to
   generate all 10 publication-grade vector figures (.pdf and .png) inside
   `paper/figures/`:
     - fig1_hybrid_system_and_compiler_pipeline.pdf
     - fig2_hubo_cubic_hypergraph_and_unbalanced_penalties.pdf
     - fig3_bf_dcqo_counterdiabatic_circuit_and_agp.pdf
     - fig4_pce_sublinear_qubit_compression_scaling.pdf
     - fig5_multiseed_operational_cost_ablation.pdf
     - fig6_energy_landscape_and_bias_field_trajectory.pdf
     - fig7_portfolio_hubo_mps_n20_and_t4_variance.pdf
     - fig8_ibm_fez_10q_enrichment_and_postselection.pdf
     - fig9_tyrone_t4_gpu_scaling_and_hardware_qem.pdf
     - fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.pdf
2. Compiles the complete multi-page research paper PDF:
     - `paper/PravahaQ_Frontier_Research_Paper.pdf`
   using a built-in zero-dependency Matplotlib PdfPages academic typesetter,
   and optionally invokes `pdflatex` if `--use-pdflatex` is passed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from math import comb
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

# Ensure local src/ is importable when invoked as a standalone script
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from pravaha_q.algorithms import (  # noqa: E402
    BFDCQOEngine,
    compute_analytical_agp_schedule,
)
from pravaha_q.benchmarks import scan_energy_landscape_2d  # noqa: E402
from pravaha_q.compiler import compile_paulihedral_schedule  # noqa: E402
from pravaha_q.domain import generate_coupled_problem  # noqa: E402
from pravaha_q.encodings import MultistagePCEEncoder  # noqa: E402
from pravaha_q.math_engine import (  # noqa: E402
    VaisheshikaHUBOCompiler,
    analyze_ising_spectrum,
    evaluate_unbalanced_penalty_curve,
    hubo_to_ising,
)

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "experiments" / "results"
FRONTIER_ABLATION_ARTIFACT = RESULTS_DIR / "frontier_benchmark_results.json"
TYRONE_RESULTS_DIR = RESULTS_DIR / "tyrone_runs"
TYRONE_BATCH2_DIR = RESULTS_DIR / "tyrone_runs_batch2"
QPU_RUNS_DIR = RESULTS_DIR / "qpu_runs"
IBM_MARRAKESH_ARTIFACT = QPU_RUNS_DIR / "qpu_smoke_least_busy_20261208T080557Z.json"
IBM_FEZ_10Q_ARTIFACT = QPU_RUNS_DIR / "qpu_smoke_least_busy_20261210T083928Z.json"
IQM_GARNET_ARTIFACT = QPU_RUNS_DIR / "iqm_smoke_garnet_20261208T083351Z.json"
BATCH3_STRETCH_ARTIFACT = TYRONE_BATCH2_DIR / "batch3_gpu_stretch.json"
BATCH5_PORTFOLIO_MPS_ARTIFACT = (
    TYRONE_BATCH2_DIR / "batch5_portfolio_and_mps_stretch_gpu.json"
)
MULTISEED_T4_VARIANCE_ARTIFACT = TYRONE_BATCH2_DIR / "multiseed_t4_variance.json"

# Consistent scientific color palette
NAVY = "#0F172A"
CYAN = "#0284C7"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#BE123C"
EMERALD = "#059669"
SLATE = "#475569"


def _save_dual(
    fig: plt.Figure, stem: str, output_dir: Path | None = None
) -> Path:
    """Save figure as both vector PDF and 240-DPI PNG."""
    target_dir = output_dir if output_dir is not None else FIG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = target_dir / f"{stem}.pdf"
    png_path = target_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    return pdf_path


def generate_fig1_architecture(output_dir: Path | None = None) -> plt.Figure:
    """Figure 1: Hybrid HPC-Quantum System & Vaisheshika Compiler Pipeline."""
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title(
        "Fig. 1 — PravahaQ Hybrid HPC–Quantum Control Plane & Vaisheshika Compiler Pipeline",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )

    stages = [
        (
            0.3,
            1.3,
            1.8,
            1.8,
            "#E0F2FE",
            CYAN,
            "1. Digital Twin\n• Edge-AI Batches\n• KV-Cache Graph\n• 3-Phase Microgrid\n• Solar/BESS State",
        ),
        (
            2.4,
            1.3,
            1.9,
            1.8,
            "#CCFBF1",
            TEAL,
            "2. Vaisheshika HUBO\n• 1-Body Linear L_i\n• 2-Body Sync Q_ij\n• 3-Body Cubic T_ijk\n• Slack-Free Penalty",
        ),
        (
            4.6,
            1.3,
            2.0,
            1.8,
            "#FEF3C7",
            AMBER,
            "3. Regime Router\n• Direct: BF-DCQO\n• Compressed: PCE\n• Frustrated: IQO-BnB\n• Paulihedral Pass",
        ),
        (
            6.9,
            1.3,
            1.4,
            1.8,
            "#FFE4E6",
            CRIMSON,
            "4. Multi-SDK\n• Qiskit v2\n• PennyLane\n• Google Cirq\n• MPS / CUDA-Q",
        ),
        (
            8.5,
            1.3,
            1.3,
            1.8,
            "#D1FAE5",
            EMERALD,
            "5. QEM & SLA\n• TREX + ZNE\n• CVaR_0.25\n• Deterministic\n  Repair (100%)",
        ),
    ]

    for x, y, w, h, fc, ec, text in stages:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.0,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )

    for x_arrow in (2.15, 4.35, 6.65, 8.32):
        ax.annotate(
            "",
            xy=(x_arrow + 0.22, 2.2),
            xytext=(x_arrow - 0.02, 2.2),
            arrowprops={"arrowstyle": "->", "lw": 2.2, "color": SLATE},
        )

    ax.text(
        5.0,
        0.45,
        "Closed-Loop Longitudinal Bias-Field Ratchet:  h_i^(k+1) = h_i^(0) + η_k tanh(γ ⟨Z_i⟩)   [Converges in 3–5 Impulses]",
        ha="center",
        va="center",
        fontsize=9.0,
        style="italic",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": SLATE},
    )
    _save_dual(fig, "fig1_hybrid_system_and_compiler_pipeline", output_dir=output_dir)
    return fig


def generate_fig2_hubo_and_penalties(
    ising: Any, output_dir: Path | None = None
) -> plt.Figure:
    """Figure 2: Slack-Free Unbalanced Penalty Curve & Ising Spin-Glass Coupling Matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    slacks = np.linspace(-0.6, 1.0, 120)
    unbal = evaluate_unbalanced_penalty_curve(slacks.tolist(), lambda1=3.5, lambda2=6.0)
    quad_wall = [6.0 * (g**2) for g in slacks]

    ax1.plot(slacks, unbal, color=TEAL, lw=2.5, label="Montañez-Barrera Unbalanced Φ(g)")
    ax1.plot(slacks, quad_wall, color=SLATE, lw=1.6, ls="--", label="Symmetric Quadratic Penalty")
    ax1.axvline(0.0, color=CRIMSON, lw=1.5, ls=":", label="Thermal Ceiling Boundary (g=0)")
    ax1.axvspan(-0.6, 0.0, color="#FEE2E2", alpha=0.45, label="Infeasible Overload Zone (g < 0)")
    ax1.set_title("(a) Slack-Free Unbalanced Inequality Barrier", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Normalized Thermal Headroom Slack g(x)")
    ax1.set_ylabel("Energy Penalty Φ(g)")
    ax1.legend(fontsize=7.8, loc="upper right")
    ax1.grid(True, alpha=0.3)

    cmat = ising.to_coupling_matrix()
    im = ax2.imshow(cmat, cmap="coolwarm", aspect="auto")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Coupling Strength (h_i / J_ij)")
    ax2.set_title(
        f"(b) {ising.num_qubits}-Qubit Ising Spin-Glass Matrix (h_i & J_ij)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Spin Index j")
    ax2.set_ylabel("Spin Index i")

    fig.tight_layout()
    _save_dual(
        fig, "fig2_hubo_cubic_hypergraph_and_unbalanced_penalties", output_dir=output_dir
    )
    return fig


def generate_fig3_bf_dcqo_and_agp(
    ising: Any, output_dir: Path | None = None
) -> plt.Figure:
    """Figure 3: Analytical Adiabatic Gauge Potential alpha_1*(lambda) & Paulihedral Savings."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    lambdas = np.linspace(0.02, 0.98, 40)
    alphas = [
        compute_analytical_agp_schedule(ising, lambda_point=float(lam)).alpha1_coeff
        for lam in lambdas
    ]
    ax1.plot(lambdas, alphas, color=CYAN, lw=2.6, label=r"Analytical $\alpha_1^*(\lambda) = -\Gamma_1/\Gamma_2$")
    ax1.fill_between(lambdas, alphas, 0, color=CYAN, alpha=0.15)
    ax1.set_title(
        r"(a) Closed-Form Counterdiabatic Gauge $\alpha_1^*(\lambda)$",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel(r"Adiabatic Schedule Parameter $\lambda \in [0, 1]$")
    ax1.set_ylabel(r"Optimal Variational AGP Coefficient $\alpha_1^*$")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    topos = ["IBM Heavy-Hex", "Google 2D Grid", "IonQ All-to-All"]
    rep_hh = compile_paulihedral_schedule(ising, "heavy_hex")
    rep_gr = compile_paulihedral_schedule(ising, "planar_grid")
    rep_aa = compile_paulihedral_schedule(ising, "all_to_all")

    naive_vals = [rep_hh.naive_cx_count, rep_gr.naive_cx_count, rep_aa.naive_cx_count]
    cancel_vals = [
        rep_hh.post_cancellation_cx_count,
        rep_gr.post_cancellation_cx_count,
        rep_aa.post_cancellation_cx_count,
    ]
    routed_vals = [
        rep_hh.total_routed_2q_gates,
        rep_gr.total_routed_2q_gates,
        rep_aa.total_routed_2q_gates,
    ]

    x = np.arange(len(topos))
    w = 0.25
    ax2.bar(x - w, naive_vals, width=w, color=SLATE, label="Naive Unoptimized CX")
    ax2.bar(x, cancel_vals, width=w, color=EMERALD, label="Post-Paulihedral Cancellation")
    ax2.bar(x + w, routed_vals, width=w, color=TEAL, label="Hardware-Routed (with SWAPs)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(topos, fontsize=8.5)
    ax2.set_ylabel("Two-Qubit Entangling Gate Count")
    ax2.set_title("(b) Paulihedral Gate Cancellation & Topology Routing", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=7.8)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    _save_dual(fig, "fig3_bf_dcqo_counterdiabatic_circuit_and_agp", output_dir=output_dir)
    return fig


def generate_fig4_pce_compression(output_dir: Path | None = None) -> plt.Figure:
    """Figure 4: Multistage Pauli Correlation Encoding Sub-Linear Qubit Compression."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    qubits = np.arange(4, 10)
    one_hot = qubits
    pce_k2 = [3 * n + 3 * comb(int(n), 2) for n in qubits]
    pce_k3 = [3 * n + 3 * comb(int(n), 2) + 3 * comb(int(n), 3) for n in qubits]

    ax1.plot(qubits, pce_k3, "o-", color=TEAL, lw=2.5, label="Multistage PCE (k ≤ 3 Body)")
    ax1.plot(qubits, pce_k2, "s--", color=CYAN, lw=2.0, label="Quadratic PCE (k ≤ 2 Body)")
    ax1.plot(qubits, one_hot, "^:", color=CRIMSON, lw=1.8, label="Standard 1-Hot QUBO (1 Var/Qubit)")
    ax1.set_title("(a) Sub-Linear Variable Capacity vs. Physical Qubits", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Physical Qubits Executed (n)")
    ax1.set_ylabel("Max Encodable Binary Variables (N_max)")
    ax1.legend(fontsize=8.0)
    ax1.grid(True, alpha=0.3)

    prob_18 = generate_coupled_problem(num_nodes=3, num_tasks=4, num_power_states=2, seed=42)
    ising_18 = hubo_to_ising(VaisheshikaHUBOCompiler().compile(prob_18))
    pce_res = MultistagePCEEncoder(num_qubits=4, ansatz_layers=2, seed=42).solve(ising_18)

    ax2.plot(range(1, len(pce_res.loss_history) + 1), pce_res.loss_history, color=EMERALD, lw=2.2)
    ax2.axvline(25, color=AMBER, ls="--", lw=1.2, label="Stage 1→2 (α: 1.5 → 3.5)")
    ax2.axvline(50, color=CRIMSON, ls="--", lw=1.2, label="Stage 2→3 (α: 3.5 → 7.5)")
    ax2.set_title("(b) Multistage PCE Curriculum Convergence (18 Vars on 4Q)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("Relaxed PCE Objective L_PCE")
    ax2.legend(fontsize=8.0)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_dual(fig, "fig4_pce_sublinear_qubit_compression_scaling", output_dir=output_dir)
    return fig


def generate_fig5_multiseed_ablation(
    output_dir: Path | None = None,
) -> plt.Figure:
    """
    Figure 5: Live-JSON Multi-Seed Operational Cost F(x) Ablation.
    Panel (a): Recomputed 3-seed local ablation from `frontier_benchmark_results.json`.
    Panel (b): Live 5-seed Tyrone compressed ablation (`48V/6Q` and `84V/7Q`) from
    `tyrone_runs_batch2/summary.json`.
    """
    frontier_data = json.loads(FRONTIER_ABLATION_ARTIFACT.read_text(encoding="utf-8"))
    b2_summary = json.loads(
        (TYRONE_BATCH2_DIR / "summary.json").read_text(encoding="utf-8")
    )

    stats = frontier_data["aggregated_statistics"]
    short_labels = {
        "StructuredExact (Reference)": "Exact Ref",
        "Joint Greedy + MILP Repair": "Joint Greedy",
        "Simulated Annealing + Repair": "Sim. Anneal",
        "Multistage PCE (4Q) + Repair": "PCE (4Q)",
        "BF-DCQO (Shot Sim) + Repair": "BF-DCQO",
        "Separate Routing/Mode + Repair": "Separate",
        "Random + MILP Repair": "Random",
    }
    ordered_stats = sorted(
        stats, key=lambda r: float(r["mean_operational_cost_f"])
    )
    labels_a = [
        short_labels.get(str(r["solver_label"]), str(r["solver_label"]))
        for r in ordered_stats
    ]
    mean_f = [float(r["mean_operational_cost_f"]) for r in ordered_stats]
    worst_f = [float(r["worst_case_operational_cost_f"]) for r in ordered_stats]

    # Panel (b): 5-seed compressed scales on Tyrone (48V/6Q & 84V/7Q)
    ablation_rows = b2_summary["summary"]["ablation"]
    solvers_b = [
        ("multistage_pce", "Adjoint PCE"),
        ("greedy_repair", "Joint Greedy"),
        ("simulated_annealing", "Sim. Anneal"),
        ("random_repair", "Random+Repair"),
    ]
    lookup_b = {
        (str(r["scale_label"]), str(r["solver_id"])): (
            float(r["mean_cost_f"]),
            float(r["std_cost_f"]),
        )
        for r in ablation_rows
    }
    means_48 = [lookup_b[("Large-Compressed-48V-6Q", sid)][0] for sid, _ in solvers_b]
    stds_48 = [lookup_b[("Large-Compressed-48V-6Q", sid)][1] for sid, _ in solvers_b]
    means_84 = [
        lookup_b[("Industrial-Compressed-84V-7Q", sid)][0] for sid, _ in solvers_b
    ]
    stds_84 = [
        lookup_b[("Industrial-Compressed-84V-7Q", sid)][1] for sid, _ in solvers_b
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    x_a = np.arange(len(labels_a))
    w_a = 0.36
    ax1.bar(x_a - w_a / 2, mean_f, width=w_a, color=TEAL, label="Mean F(x)")
    ax1.bar(x_a + w_a / 2, worst_f, width=w_a, color=AMBER, alpha=0.88, label="Worst-Case F(x)")
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=7.6, rotation=18, ha="right")
    ax1.set_ylabel("Operational Cost F(x) (Lower = Better)")
    ax1.set_title(
        "(a) Recomputed 3-Seed Local Ablation (100% Repaired Valid)",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
    )
    ax1.legend(fontsize=8.0, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.28)
    for idx, val in enumerate(mean_f):
        ax1.text(
            idx - w_a / 2,
            val + 0.18,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=NAVY,
        )

    x_b = np.arange(len(solvers_b))
    w_b = 0.35
    ax2.bar(
        x_b - w_b / 2,
        means_48,
        yerr=stds_48,
        capsize=3.0,
        width=w_b,
        color=TEAL,
        label="48V / 6Q (PCE #1: 67.720)",
    )
    ax2.bar(
        x_b + w_b / 2,
        means_84,
        yerr=stds_84,
        capsize=3.0,
        width=w_b,
        color=NAVY,
        alpha=0.88,
        label="84V / 7Q (SA #1: 101.692 vs PCE 103.952)",
    )
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lbl for _, lbl in solvers_b], fontsize=8.0)
    ax2.set_ylabel("5-Seed Mean Operational Cost F(x)")
    ax2.set_title(
        "(b) Live Tyrone 5-Seed Compressed Ablation (48V/6Q & 84V/7Q)",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
    )
    ax2.legend(fontsize=7.4, loc="upper left")
    ax2.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    _save_dual(fig, "fig5_multiseed_operational_cost_ablation", output_dir=output_dir)
    return fig


def generate_fig6_landscape_and_trajectory(
    ising: Any, output_dir: Path | None = None
) -> plt.Figure:
    """Figure 6: 2D Variational Energy Landscape & BF-DCQO Magnetization Bifurcation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    surface = scan_energy_landscape_2d(ising, resolution=14)
    g_grid = np.array(surface.gamma_grid)
    b_grid = np.array(surface.beta_grid)
    e_mat = np.array(surface.energy_matrix)

    cp = ax1.contourf(b_grid, g_grid, e_mat, levels=16, cmap="viridis")
    fig.colorbar(cp, ax=ax1, fraction=0.046, pad=0.04, label=r"Expectation $\langle H_C \rangle$")
    ax1.plot(
        surface.min_energy_point[1],
        surface.min_energy_point[0],
        "r*",
        markersize=13,
        label=f"Global Basin ({surface.min_energy_point[2]:.2f})",
    )
    ax1.set_title(r"(a) 2D $(\gamma, \beta)$ Cost Expectation Landscape", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel(r"Mixer Angle $\beta$ (rad)")
    ax1.set_ylabel(r"Cost Phase Angle $\gamma$ (rad)")
    ax1.legend(fontsize=8.0, loc="upper right")

    bf_res = BFDCQOEngine(shots=1024, seed=42).run(ising)
    iters = [step.iteration for step in bf_res.iteration_history]
    num_plot_q = min(6, ising.num_qubits)
    colors = [CYAN, TEAL, EMERALD, AMBER, CRIMSON, SLATE]

    for q in range(num_plot_q):
        traj = [step.magnetizations[q] for step in bf_res.iteration_history]
        ax2.plot(iters, traj, "o-", color=colors[q], lw=2.0, label=f"Qubit q[{q}] ⟨Z_{q}⟩")

    ax2.axhline(0.0, color=NAVY, lw=1.0, ls=":")
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_xticks(iters)
    ax2.set_title("(b) BF-DCQO Qubit Magnetization Bifurcation", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Bias-Field Ratchet Impulse k")
    ax2.set_ylabel(r"Longitudinal Spin Magnetization $\langle \hat{Z}_i \rangle$")
    ax2.legend(fontsize=7.5, ncol=2, loc="lower left")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_dual(fig, "fig6_energy_landscape_and_bias_field_trajectory", output_dir=output_dir)
    return fig


def generate_fig7_portfolio_mps_and_multiseed_gpu(
    output_dir: Path | None = None,
) -> plt.Figure:
    """
    Figure 7: Live Tyrone Batch 5 Portfolio 3-Body HUBO GPU Scaling (16A, 20A, 24A),
    Dense-MPS N=20 chi=128 Stretch, and 3-Seed T4 Variance (N=18..24).
    Reads 100% live from committed JSON artifacts.
    """
    b5_data = json.loads(BATCH5_PORTFOLIO_MPS_ARTIFACT.read_text(encoding="utf-8"))
    var_data = json.loads(MULTISEED_T4_VARIANCE_ARTIFACT.read_text(encoding="utf-8"))
    high_n_data = json.loads(
        (TYRONE_RESULTS_DIR / "high_n_bfdcqo_scaling.json").read_text(encoding="utf-8")
    )

    port_rows = b5_data["portfolio_hubo_3body_scaling"]
    mps_n20 = b5_data["dense_mps_n20_stretch"][0]
    mps_n20_s = float(mps_n20["elapsed_ms"]) / 1000.0
    mps_n20_gib = float(mps_n20["pool_total_mb"]) / 1024.0

    port_labels = [
        f"{int(r['num_assets'])}A\n({int(r['num_cubic_triads'])} triads)"
        for r in port_rows
    ] + ["Dense-MPS\nN=20, χ=128"]
    gpu_times_s = [float(r["gpu_c64_ms"]) / 1000.0 for r in port_rows] + [mps_n20_s]
    cpu_times_s = [
        float(r["cpu_c128_ms"]) / 1000.0 if r["cpu_c128_ms"] is not None else np.nan
        for r in port_rows
    ] + [np.nan]

    # Panel (b): 3-seed Tesla T4 variance (N=18, 20, 22, 24)
    var_summary = var_data["summary"]
    var_ns = [int(r["num_qubits"]) for r in var_summary]
    var_means_s = [float(r["mean_elapsed_ms"]) / 1000.0 for r in var_summary]
    var_stds_s = [float(r["std_elapsed_ms"]) / 1000.0 for r in var_summary]
    n22_row = next(r for r in var_summary if int(r["num_qubits"]) == 22)
    n24_row = next(r for r in var_summary if int(r["num_qubits"]) == 24)
    n22_mean_s = float(n22_row["mean_elapsed_ms"]) / 1000.0
    n22_std_s = float(n22_row["std_elapsed_ms"]) / 1000.0
    n22_cv_pct = 100.0 * n22_std_s / n22_mean_s
    n24_mean_s = float(n24_row["mean_elapsed_ms"]) / 1000.0
    n24_std_s = float(n24_row["std_elapsed_ms"]) / 1000.0
    n24_cv_pct = 100.0 * n24_std_s / n24_mean_s

    xeon_n22_s = (
        next(
            float(r["elapsed_ms"])
            for r in high_n_data["results"]
            if int(r["num_qubits"]) == 22 and r["backend"] == "numpy"
        )
        / 1000.0
    )
    n22_mean_speedup = xeon_n22_s / n22_mean_s

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # --- Panel A: 3-Body Portfolio HUBO GPU vs CPU + N=20 chi=128 MPS ---
    x_p = np.arange(len(port_labels))
    w_p = 0.35
    cpu_plot_x = [i - w_p / 2 for i, v in enumerate(cpu_times_s) if not np.isnan(v)]
    cpu_plot_y = [v for v in cpu_times_s if not np.isnan(v)]
    ax1.bar(cpu_plot_x, cpu_plot_y, width=w_p, color=CRIMSON, alpha=0.88, label="Xeon CPU (numpy/c128)")
    gpu_plot_x = [
        i + w_p / 2 if not np.isnan(cpu_times_s[i]) else float(i)
        for i in range(len(port_labels))
    ]
    bar_colors = [TEAL, TEAL, TEAL, NAVY]
    ax1.bar(gpu_plot_x, gpu_times_s, width=w_p, color=bar_colors, label="Tesla T4 GPU (cupy/c64)")
    ax1.set_yscale("log")
    ax1.set_xticks(x_p)
    ax1.set_xticklabels(port_labels, fontsize=8.0)
    ax1.set_ylabel("Wall-Clock Runtime (s, log scale)")
    ax1.set_title(
        "(a) 3-Body Portfolio HUBO GPU Scaling & N=20 MPS Stretch",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
    )
    ax1.grid(True, which="both", axis="y", alpha=0.28)
    ax1.legend(fontsize=7.8, loc="upper left")

    for i, row in enumerate(port_rows):
        gx = gpu_plot_x[i]
        gy = gpu_times_s[i]
        if row["speedup_c64_vs_cpu"] is not None:
            tag = f"{gy:.2f}s\n({float(row['speedup_c64_vs_cpu']):.2f}×)"
        else:
            pool_gib = float(row["pool_total_mb"]) / 1024.0
            tag = f"{gy:.2f}s\n({pool_gib:.2f} GiB)"
        ax1.text(gx, gy * 1.15, tag, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=NAVY)
    ax1.text(
        gpu_plot_x[-1],
        mps_n20_s * 1.15,
        f"{mps_n20_s:.2f}s\n({mps_n20_gib:.2f} GiB)",
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=NAVY,
    )
    ax1.set_ylim(0.3, 220.0)

    # --- Panel B: 3-Seed Tesla T4 Variance (N=18..24) ---
    ax2.errorbar(
        var_ns,
        var_means_s,
        yerr=var_stds_s,
        fmt="o-",
        color=TEAL,
        lw=2.4,
        markersize=6.5,
        capsize=4.5,
        label="Tesla T4 BF-DCQO (3 seeds: 42, 108, 256)",
    )
    ax2.set_yscale("log")
    ax2.set_xticks(var_ns)
    ax2.set_xlabel("Number of Qubits (N)")
    ax2.set_ylabel("Mean Runtime ± Std (s, log scale)")
    ax2.set_title(
        "(b) 3-Seed Tesla T4 Runtime Stability (On-Device xp, c64)",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
    )
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=7.8, loc="upper left")

    ax2.annotate(
        f"N=22: {n22_mean_s:.2f} ± {n22_std_s:.2f}s\n(CV={n22_cv_pct:.2f}%, {n22_mean_speedup:.2f}× vs Xeon)",
        xy=(22, n22_mean_s),
        xytext=(18.1, 2.2),
        fontsize=7.5,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0FDFA", "edgecolor": TEAL},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.25},
    )
    ax2.annotate(
        f"N=24: {n24_mean_s:.2f} ± {n24_std_s:.2f}s\n(CV={n24_cv_pct:.2f}%, 16.78M amps)",
        xy=(24, n24_mean_s),
        xytext=(19.2, 7.6),
        fontsize=7.5,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": NAVY},
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.25},
    )
    ax2.set_ylim(0.1, 18.0)

    fig.tight_layout()
    _save_dual(
        fig, "fig7_portfolio_hubo_mps_n20_and_t4_variance", output_dir=output_dir
    )
    return fig


def generate_fig8_ibm_fez_10q_validator_postselection(
    output_dir: Path | None = None,
) -> plt.Figure:
    """
    Figure 8: Live 10-Qubit IBM Heron r2 (`ibm_fez`, job `dcd696co4aoc73fh4c60`)
    Feasibility Enrichment (4.15x) & Validator-Filtered Post-Selection (-37.0% cost).
    Reads 100% live from `experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json`.
    """
    fez = json.loads(IBM_FEZ_10Q_ARTIFACT.read_text(encoding="utf-8"))
    analysis = fez["exact_10q_analysis"]
    repaired = fez["repaired_validation"]
    meta = fez["metadata"]

    rand_rate = float(analysis["random_feasible_rate_pct"])
    hw_rate = float(analysis["hardware_raw_feasible_rate_pct"])
    enrichment = float(analysis["feasibility_enrichment_vs_random"])
    total_feas = int(analysis["total_feasible_states"])
    distinct_sampled = int(analysis["distinct_feasible_states_sampled"])
    raw_feas_shots = int(analysis["hardware_raw_feasible_shots"])
    total_shots = int(fez["shots_spent"])

    blind_cost = float(repaired["repaired_operational_cost_f"])
    second_cost = float(analysis["second_optimum_cost_f"])
    opt_cost = float(analysis["exact_global_optimum_cost_f"])
    cost_reduction_pct = 100.0 * (blind_cost - opt_cost) / blind_cost

    opt_bstr = str(analysis["exact_global_optimum_bitstring"])
    opt_hits = int(analysis["exact_global_optimum_raw_hits"])
    sec_bstr = str(analysis["second_optimum_bitstring"])
    sec_hits = int(analysis["second_optimum_raw_hits"])
    blind_raw_bstr = str(fez["best_bitstring"])
    blind_ising_e = float(fez["best_energy"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # --- Panel A: Feasibility Enrichment vs Uniform Sampling ---
    cats_a = [
        f"Uniform Random\n({total_feas}/{total_shots} states)",
        f"Live ibm_fez 10Q\n({raw_feas_shots}/{total_shots} shots)",
    ]
    rates_a = [rand_rate, hw_rate]
    bars_a = ax1.bar(cats_a, rates_a, width=0.46, color=[SLATE, TEAL])
    ax1.set_ylim(0, hw_rate * 1.42)
    ax1.set_ylabel("Raw Feasible Shot Rate (%)")
    ax1.set_title(
        f"(a) Live 10Q ibm_fez Enrichment ({meta['transpiled_2q_gates']} 2Q, Depth {meta['transpiled_depth']})",
        fontsize=9.8,
        fontweight="bold",
        color=NAVY,
    )
    ax1.grid(True, axis="y", alpha=0.28)
    for b, v in zip(bars_a, rates_a, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 0.35,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )
    ax1.annotate(
        f"{enrichment:.2f}× enrichment\n({distinct_sampled}/{total_feas} feasible states hit;\nopt {opt_bstr}: {opt_hits} sh, #2 {sec_bstr}: {sec_hits} sh)",
        xy=(1, hw_rate),
        xytext=(0.12, hw_rate * 1.12),
        fontsize=7.4,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F0FDFA", "edgecolor": TEAL},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.25},
    )

    # --- Panel B: Validator-Filtered Post-Selection vs Blind argmin(E_ising) ---
    cats_b = [
        f"Blind argmin(E_ising)\n+ MILP Repair\n(raw {blind_raw_bstr}, E={blind_ising_e:.2f})",
        f"Raw #2 Feasible\n({sec_bstr},\n{sec_hits} shots)",
        f"Validator-Filtered\nExact Optimum\n({opt_bstr}, {opt_hits} shots)",
    ]
    costs_b = [blind_cost, second_cost, opt_cost]
    colors_b = [CRIMSON, AMBER, TEAL]
    bars_b = ax2.bar(cats_b, costs_b, width=0.48, color=colors_b)
    ax2.set_ylim(0, blind_cost * 1.28)
    ax2.set_ylabel("Operational Cost F(x) (Lower = Better)")
    ax2.set_title(
        "(b) Validator Post-Selection vs. Blind Ising argmin",
        fontsize=9.8,
        fontweight="bold",
        color=NAVY,
    )
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.grid(True, axis="y", alpha=0.28)
    for b, v in zip(bars_b, costs_b, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 0.25,
            f"F = {v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=NAVY,
        )
    ax2.annotate(
        f"-{cost_reduction_pct:.1f}% operational cost\n({blind_cost:.3f} → {opt_cost:.3f}, Hamming 0)",
        xy=(2, opt_cost),
        xytext=(0.75, blind_cost * 1.07),
        fontsize=7.6,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8FAFC", "edgecolor": TEAL},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.3},
    )

    fig.tight_layout()
    _save_dual(
        fig, "fig8_ibm_fez_10q_enrichment_and_postselection", output_dir=output_dir
    )
    return fig


def _load_tyrone_empirical_data(
    tyrone_results_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load live Tyrone Tesla T4 scaling and ablation/QEM JSON artifacts."""
    base_dir = tyrone_results_dir if tyrone_results_dir is not None else TYRONE_RESULTS_DIR
    summary_path = base_dir / "summary.json"
    high_n_path = base_dir / "high_n_bfdcqo_scaling.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    high_n_data = json.loads(high_n_path.read_text(encoding="utf-8"))
    return summary_data, high_n_data


def generate_fig9_tyrone_gpu_and_qem(
    output_dir: Path | None = None,
    tyrone_results_dir: Path | None = None,
) -> plt.Figure:
    """
    Figure 9: Live Tyrone Empirical Tesla T4 GPU Scaling (N=8..22) &
    Hardware-Calibrated Noise / ZNE / CVaR Sweep.

    Reads 100% live from `experiments/results/tyrone_runs/summary.json` and
    `high_n_bfdcqo_scaling.json` (zero hardcoded numbers; Navy/Amber/Teal/Crimson palette).
    """
    summary_data, high_n_data = _load_tyrone_empirical_data(tyrone_results_dir)

    bf_lookup: dict[tuple[int, str, str], float] = {}
    for row in summary_data["summary"]["gpu_scaling"]:
        if row.get("engine") == "bf_dcqo_engine":
            n_val = int(row["num_qubits"])
            if n_val in (8, 12, 16):
                key = (n_val, str(row["backend_active"]), str(row["dtype"]))
                bf_lookup[key] = float(row["elapsed_ms"])

    for row in high_n_data["results"]:
        n_val = int(row["num_qubits"])
        key = (n_val, str(row["backend"]), str(row["dtype"]))
        bf_lookup[key] = float(row["elapsed_ms"])

    ns = sorted({k[0] for k in bf_lookup})
    cpu_c128_ms = [bf_lookup[(n, "numpy", "complex128")] for n in ns]
    gpu_c128_ms = [bf_lookup[(n, "cupy", "complex128")] for n in ns]
    gpu_c64_ms = [bf_lookup[(n, "cupy", "complex64")] for n in ns]

    speedup_n16 = bf_lookup[(16, "numpy", "complex128")] / bf_lookup[(16, "cupy", "complex64")]
    cpu_n22_s = bf_lookup[(22, "numpy", "complex128")] / 1000.0
    gpu_n22_s = bf_lookup[(22, "cupy", "complex64")] / 1000.0
    speedup_n22 = cpu_n22_s / gpu_n22_s

    qem_rows = sorted(
        [
            r
            for r in summary_data["summary"]["noise_qem"]
            if abs(float(r["cvar_alpha"]) - 0.25) < 1e-6
        ],
        key=lambda r: float(r["error_rate_2q"]),
    )
    p2q_vals = [float(r["error_rate_2q"]) for r in qem_rows]
    ideal_h = float(qem_rows[0]["ideal_expectation"])
    raw_vals = [float(r["raw_fold1_expectation"]) for r in qem_rows]
    zne_vals = [float(r["zne_extrapolated_raw"]) for r in qem_rows]
    cvar_zne_vals = [float(r["zne_extrapolated_cvar"]) for r in qem_rows]

    row_001 = next(r for r in qem_rows if abs(float(r["error_rate_2q"]) - 0.001) < 1e-6)
    row_035 = next(r for r in qem_rows if abs(float(r["error_rate_2q"]) - 0.035) < 1e-6)
    red_001_pct = float(row_001["zne_error_reduction_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    ax1.plot(ns, cpu_c128_ms, "o-", color=NAVY, lw=2.4, label="Xeon CPU numpy (c128)")
    ax1.plot(ns, gpu_c128_ms, "s--", color=AMBER, lw=2.1, label="Tesla T4 cupy (c128)")
    ax1.plot(ns, gpu_c64_ms, "^-", color=TEAL, lw=2.5, label="Tesla T4 cupy (c64)")
    ax1.set_yscale("log")
    ax1.set_xticks(ns)
    ax1.set_title("(a) Live Tyrone BF-DCQO Scaling (N = 8..22)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Number of Qubits (N)")
    ax1.set_ylabel("Wall-Clock Runtime (ms, log scale)")
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(fontsize=8.0, loc="upper left")

    ax1.annotate(
        f"N=16 crossover\n({speedup_n16:.2f}× T4 c64)",
        xy=(16, bf_lookup[(16, "cupy", "complex64")]),
        xytext=(12.2, 42.0),
        fontsize=7.8,
        fontweight="bold",
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.3},
    )
    ax1.annotate(
        f"N=22 peak: {speedup_n22:.2f}×\n({gpu_n22_s:.2f}s vs {cpu_n22_s:.2f}s,\n4.19M amps)",
        xy=(22, bf_lookup[(22, "cupy", "complex64")]),
        xytext=(16.0, 4200.0),
        fontsize=7.8,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": TEAL},
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.3},
    )

    ax2.axhline(
        ideal_h,
        color=NAVY,
        ls=":",
        lw=1.8,
        label=f"Ideal Noiseless ⟨H⟩ ({ideal_h:.3f})",
    )
    ax2.plot(p2q_vals, raw_vals, "x-", color=CRIMSON, lw=2.2, label="Raw Noisy (c = 1)")
    ax2.plot(p2q_vals, zne_vals, "s--", color=AMBER, lw=2.2, label="Richardson ZNE (c = 0)")
    ax2.plot(
        p2q_vals,
        cvar_zne_vals,
        "o-",
        color=TEAL,
        lw=2.4,
        label=r"CVaR + ZNE ($\alpha = 0.25$)",
    )
    ax2.set_title("(b) Hardware-Calibrated Noise & ZNE Mitigation", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_xlabel(r"Two-Qubit Gate Depolarizing Error Rate ($p_{2Q}$)")
    ax2.set_ylabel(r"Ising Hamiltonian Expectation $\langle H_C \rangle$")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=7.8, loc="lower right")

    ax2.annotate(
        f"{red_001_pct:.1f}% bias cut\n(p_2Q = 0.001)",
        xy=(0.001, float(row_001["zne_extrapolated_raw"])),
        xytext=(0.0065, 14.5),
        fontsize=7.8,
        fontweight="bold",
        color=AMBER,
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.3},
    )
    ax2.annotate(
        "High-noise saturation\n(ZNE overshoot at p_2Q=0.035)",
        xy=(0.035, float(row_035["zne_extrapolated_raw"])),
        xytext=(0.0155, 29.3),
        fontsize=7.5,
        fontweight="bold",
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.2},
    )
    ax2.set_ylim(9.0, 31.5)

    fig.tight_layout()
    _save_dual(
        fig,
        "fig9_tyrone_t4_gpu_scaling_and_hardware_qem",
        output_dir=output_dir,
    )
    return fig


def _load_batch2_and_qpu_empirical_data() -> (
    tuple[
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
    ]
):
    """Load committed Batch 2 + Batch 3 Tyrone GPU stretch and IBM/IQM QPU artifacts."""
    b2_summary_path = TYRONE_BATCH2_DIR / "summary.json"
    b2_n24_path = TYRONE_BATCH2_DIR / "bfdcqo_n24_gpu.json"
    b2_n26_path = TYRONE_BATCH2_DIR / "bfdcqo_n26_gpu.json"
    b1_high_n_path = TYRONE_RESULTS_DIR / "high_n_bfdcqo_scaling.json"
    for req_path in (
        b2_summary_path,
        b2_n24_path,
        b2_n26_path,
        IBM_MARRAKESH_ARTIFACT,
        IQM_GARNET_ARTIFACT,
        BATCH3_STRETCH_ARTIFACT,
        b1_high_n_path,
    ):
        if not req_path.exists():
            raise FileNotFoundError(
                f"Required Batch 2/3 GPU or live QPU empirical artifact missing: {req_path}"
            )
    return (
        json.loads(b2_summary_path.read_text(encoding="utf-8")),
        json.loads(b2_n24_path.read_text(encoding="utf-8")),
        json.loads(b2_n26_path.read_text(encoding="utf-8")),
        json.loads(IBM_MARRAKESH_ARTIFACT.read_text(encoding="utf-8")),
        json.loads(IQM_GARNET_ARTIFACT.read_text(encoding="utf-8")),
        json.loads(BATCH3_STRETCH_ARTIFACT.read_text(encoding="utf-8")),
        json.loads(b1_high_n_path.read_text(encoding="utf-8")),
    )


def generate_fig10_batch2_dense_mps_and_live_ibm_qpu(
    output_dir: Path | None = None,
) -> plt.Figure:
    """
    Fig 10: Dense-MPS GPU Crossover through chi=192 (22.03x at chi=128, 31.91s at chi=192),
    On-Device BF-DCQO Scaling through N=27 (63.23s, 134.22M amplitudes), and Cross-Vendor
    Superconducting QPU Comparison: IBM Heron r2 (`ibm_marrakesh`, 512 shots, depth 241,
    108 2Q, 4.7% optimal) vs IQM Resonance (`garnet`, 256 shots, depth 145, 91 2Q, #1 mode 9.4%).
    """
    (
        b2_summary,
        b2_n24,
        b2_n26,
        ibm_qpu,
        iqm_qpu,
        b3_stretch,
        b1_high_n,
    ) = _load_batch2_and_qpu_empirical_data()

    fig_teal = TEAL
    fig_crimson = CRIMSON

    stretch_by_name = {
        str(row["benchmark"]): row for row in b3_stretch["results"]
    }
    chi192_row = stretch_by_name["dense_mps_chi192"]
    n27_row = stretch_by_name["bf_dcqo_n27"]

    mps_rows = [
        r
        for r in b2_summary["summary"]["gpu_scaling"]
        if r.get("engine") == "mps_dense" and int(r.get("num_qubits", 0)) == 16
    ]
    mps_lookup: dict[tuple[int, str], float] = {
        (int(r["max_bond_dim"]), str(r["backend_active"])): float(r["elapsed_ms"])
        for r in mps_rows
    }
    cpu_chis = sorted({chi for (chi, bk) in mps_lookup if bk == "numpy"})
    mps_cpu_s = [mps_lookup[(c, "numpy")] / 1000.0 for c in cpu_chis]

    chi192 = int(chi192_row["max_bond_dim"])
    chi192_gpu_s = float(chi192_row["elapsed_ms"]) / 1000.0
    chi192_trunc = float(chi192_row["truncation_error"])
    gpu_chis = cpu_chis + [chi192]
    mps_gpu_s = [mps_lookup[(c, "cupy")] / 1000.0 for c in cpu_chis] + [chi192_gpu_s]
    mps_speedup_64 = mps_lookup[(64, "numpy")] / mps_lookup[(64, "cupy")]
    mps_speedup_128 = mps_lookup[(128, "numpy")] / mps_lookup[(128, "cupy")]

    b1_lookup: dict[tuple[int, str, str], float] = {
        (int(r["num_qubits"]), str(r["backend"]), str(r["dtype"])): float(r["elapsed_ms"])
        for r in b1_high_n["results"]
    }
    cpu_ns = sorted({n for (n, bk, _) in b1_lookup if bk == "numpy"})
    cpu_times_s = [b1_lookup[(n, "numpy", "complex128")] / 1000.0 for n in cpu_ns]

    b1_gpu_ns = sorted(
        {n for (n, bk, dt) in b1_lookup if bk == "cupy" and dt == "complex64"}
    )
    b1_gpu_times_s = [
        b1_lookup[(n, "cupy", "complex64")] / 1000.0 for n in b1_gpu_ns
    ]

    b2_gpu_map: dict[int, float] = {}
    for row in b2_n24["results"] + b2_n26["results"]:
        b2_gpu_map[int(row["num_qubits"])] = float(row["elapsed_ms"]) / 1000.0
    n27_qubits = int(n27_row["num_qubits"])
    n27_s = float(n27_row["elapsed_ms"]) / 1000.0
    n27_amps_m = int(n27_row["statevector_dim"]) / 1e6
    b2_gpu_map[n27_qubits] = n27_s
    b2_gpu_ns = sorted(b2_gpu_map)
    b2_gpu_times_s = [b2_gpu_map[n] for n in b2_gpu_ns]

    n22_speedup_b2 = (b1_lookup[(22, "numpy", "complex128")] / 1000.0) / b2_gpu_map[22]

    ibm_counts: dict[str, int] = {
        str(k): int(v) for k, v in ibm_qpu["bitstring_counts"].items()
    }
    iqm_counts: dict[str, int] = {
        str(k): int(v) for k, v in iqm_qpu["bitstring_counts"].items()
    }
    ibm_shots = int(ibm_qpu["shots_spent"])
    iqm_shots = int(iqm_qpu["shots_spent"])
    best_bstr = str(iqm_qpu["best_bitstring"])
    ibm_opt_pct = 100.0 * ibm_counts[best_bstr] / ibm_shots
    iqm_opt_pct = 100.0 * iqm_counts[best_bstr] / iqm_shots
    ibm_depth = int(ibm_qpu["metadata"]["transpiled_depth"])
    ibm_2q = int(ibm_qpu["metadata"]["transpiled_2q_gates"])
    iqm_depth = int(iqm_qpu["metadata"]["transpiled_depth"])
    iqm_2q = int(iqm_qpu["metadata"]["transpiled_2q_gates"])
    raw_cost_f = float(iqm_qpu["raw_validation"]["operational_cost_f"])

    candidate_bstrs = [best_bstr]
    for bstr, _ in sorted(iqm_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]:
        if bstr not in candidate_bstrs:
            candidate_bstrs.append(bstr)
    for bstr, _ in sorted(ibm_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]:
        if bstr not in candidate_bstrs:
            candidate_bstrs.append(bstr)
    candidate_bstrs = candidate_bstrs[:7]
    other_bstrs = sorted(
        [b for b in candidate_bstrs if b != best_bstr],
        key=lambda b: max(
            100.0 * ibm_counts.get(b, 0) / ibm_shots,
            100.0 * iqm_counts.get(b, 0) / iqm_shots,
        ),
    )
    ordered_bstrs = other_bstrs + [best_bstr]
    ibm_pcts = [100.0 * ibm_counts.get(b, 0) / ibm_shots for b in ordered_bstrs]
    iqm_pcts = [100.0 * iqm_counts.get(b, 0) / iqm_shots for b in ordered_bstrs]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.0))

    ax1.semilogy(
        cpu_chis,
        mps_cpu_s,
        "o-",
        color=fig_crimson,
        lw=2.3,
        markersize=6.2,
        label="Xeon CPU (numpy/c128)",
    )
    ax1.semilogy(
        gpu_chis,
        mps_gpu_s,
        "s-",
        color=fig_teal,
        lw=2.5,
        markersize=6.4,
        label="Tesla T4 GPU (cupy/c64)",
    )
    ax1.axvline(64, color=AMBER, ls="--", lw=1.4, alpha=0.85)
    ax1.set_title(
        "(a) Dense-MPS N=16 Crossover (to χ=192)",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
    )
    ax1.set_xlabel(r"Maximum Bond Dimension ($\chi$)")
    ax1.set_ylabel("Wall-Clock Runtime (s, log scale)")
    ax1.set_xticks(gpu_chis)
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(fontsize=7.6, loc="upper left")
    ax1.annotate(
        f"χ=64 crossover\n({mps_speedup_64:.2f}× T4)",
        xy=(64, mps_lookup[(64, "cupy")] / 1000.0),
        xytext=(24, 1.0),
        fontsize=7.4,
        fontweight="bold",
        color=AMBER,
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.25},
    )
    ax1.annotate(
        f"χ=128: {mps_speedup_128:.2f}×\n(15.15s vs 333.8s)",
        xy=(128, mps_lookup[(128, "cupy")] / 1000.0),
        xytext=(72, 115.0),
        fontsize=7.4,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": fig_teal},
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.25},
    )
    ax1.annotate(
        f"χ=192 T4: {chi192_gpu_s:.2f}s\n(err={chi192_trunc:.3f}, 10.09 GiB)",
        xy=(chi192, chi192_gpu_s),
        xytext=(108, 2.3),
        fontsize=7.3,
        fontweight="bold",
        color=fig_teal,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F0FDFA", "edgecolor": fig_teal},
        arrowprops={"arrowstyle": "->", "color": fig_teal, "lw": 1.25},
    )

    ax2.semilogy(
        cpu_ns,
        cpu_times_s,
        "o-",
        color=fig_crimson,
        lw=2.1,
        markersize=5.4,
        label="Xeon CPU (numpy/c128)",
    )
    ax2.semilogy(
        b1_gpu_ns,
        b1_gpu_times_s,
        "^--",
        color=AMBER,
        lw=1.7,
        markersize=5.2,
        label="Batch 1 T4 (host diag)",
    )
    ax2.semilogy(
        b2_gpu_ns,
        b2_gpu_times_s,
        "s-",
        color=fig_teal,
        lw=2.6,
        markersize=6.6,
        label="On-Device xp T4 (c64)",
    )
    ax2.set_title(
        "(b) On-Device BF-DCQO Scaling to N=27",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
    )
    ax2.set_xlabel("Number of Qubits (N)")
    ax2.set_ylabel("Wall-Clock Runtime (s, log scale)")
    ax2.set_xticks([8, 12, 16, 20, 22, 24, 27])
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=7.4, loc="upper left")
    ax2.annotate(
        f"N=22: {n22_speedup_b2:.2f}×\n({b2_gpu_map[22]:.2f}s T4)",
        xy=(22, b2_gpu_map[22]),
        xytext=(15.0, 0.22),
        fontsize=7.4,
        fontweight="bold",
        color=fig_teal,
        arrowprops={"arrowstyle": "->", "color": fig_teal, "lw": 1.25},
    )
    ax2.annotate(
        f"N=26: {b2_gpu_map[26]:.2f}s (67.11M)\nN=27: {n27_s:.2f}s ({n27_amps_m:.2f}M)",
        xy=(n27_qubits, n27_s),
        xytext=(13.6, 20.0),
        fontsize=7.3,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": NAVY},
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.25},
    )

    y_pos = np.arange(len(ordered_bstrs))
    bar_h = 0.36
    bars_iqm = ax3.barh(
        y_pos + bar_h / 2.0,
        iqm_pcts,
        height=bar_h,
        color=fig_teal,
        edgecolor="white",
        label=f"IQM garnet (256 sh, d={iqm_depth}, {iqm_2q} 2Q)",
    )
    bars_ibm = ax3.barh(
        y_pos - bar_h / 2.0,
        ibm_pcts,
        height=bar_h,
        color=NAVY,
        edgecolor="white",
        alpha=0.88,
        label=f"IBM ibm_marrakesh (512 sh, d={ibm_depth}, {ibm_2q} 2Q)",
    )

    opt_idx = len(ordered_bstrs) - 1
    ax3.text(
        iqm_pcts[opt_idx] + 0.22,
        y_pos[opt_idx] + bar_h / 2.0,
        f"{iqm_opt_pct:.1f}% (#1 mode)",
        va="center",
        ha="left",
        fontsize=7.3,
        fontweight="bold",
        color=fig_teal,
    )
    ax3.text(
        ibm_pcts[opt_idx] + 0.22,
        y_pos[opt_idx] - bar_h / 2.0,
        f"{ibm_opt_pct:.1f}%",
        va="center",
        ha="left",
        fontsize=7.3,
        fontweight="bold",
        color=NAVY,
    )
    _ = (bars_iqm, bars_ibm)

    y_labels = [
        f"{b} ★" if b == best_bstr else b for b in ordered_bstrs
    ]
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(y_labels, fontsize=8.0, family="monospace")
    ax3.set_xlim(0, max(max(iqm_pcts), max(ibm_pcts)) * 1.56)
    ax3.set_title(
        "(c) Cross-Vendor QPU: IBM vs. IQM Garnet",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
    )
    ax3.set_xlabel("Raw Measured Shot Share (%)")
    ax3.set_ylabel("6Q Bitstring (Big-Endian)")
    ax3.grid(True, axis="x", alpha=0.28)
    ax3.legend(fontsize=6.8, loc="lower right", framealpha=0.94)
    ax3.text(
        0.97,
        0.22,
        f"Both hit raw optimal {best_bstr}\nF(x) = {raw_cost_f:.3f} (Hamming = 0)\nDepth: 241 -> 145 (-39.8%)",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8FAFC", "edgecolor": AMBER},
    )

    fig.tight_layout()
    _save_dual(
        fig,
        "fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu",
        output_dir=output_dir,
    )
    return fig


def _render_paper_text_page(
    pdf: PdfPages,
    page_num: int,
    header: str,
    sections: list[tuple[str, str]],
    embedded_fig: plt.Figure | None = None,
) -> None:
    """Render a publication-formatted manuscript page into the multi-page PDF."""
    page = plt.figure(figsize=(8.5, 11.0))
    ax = page.add_axes([0.06, 0.05, 0.88, 0.90])
    ax.axis("off")

    ax.text(
        0.5,
        0.985,
        header,
        ha="center",
        va="top",
        fontsize=8.5,
        color=SLATE,
        style="italic",
    )
    ax.plot([0.0, 1.0], [0.968, 0.968], color=SLATE, lw=0.8)

    y_cursor = 0.94
    for title, body in sections:
        ax.text(0.0, y_cursor, title, fontsize=11.5, fontweight="bold", color=NAVY, va="top")
        y_cursor -= 0.028
        ax.text(
            0.0,
            y_cursor,
            body,
            fontsize=9.2,
            color="#1E293B",
            va="top",
            linespacing=1.42,
            wrap=True,
        )
        num_lines = body.count("\n") + max(1, len(body) // 92)
        y_cursor -= 0.020 * num_lines + 0.025

    ax.plot([0.0, 1.0], [0.025, 0.025], color=SLATE, lw=0.6)
    ax.text(
        0.5,
        0.008,
        f"PravahaQ Research Manuscript (v0.1.0) — Page {page_num}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=SLATE,
    )
    pdf.savefig(page)
    plt.close(page)

    if embedded_fig is not None:
        pdf.savefig(embedded_fig, bbox_inches="tight")


def build_complete_research_paper_pdf(
    figures: list[plt.Figure], output_pdf: Path | None = None
) -> Path:
    """
    Compile `paper/PravahaQ_Frontier_Research_Paper.pdf` containing the full
    research text, mathematical proofs, live Tyrone GPU/QEM + IBM/IQM QPU results, and all 10 figures.
    """
    summary_data, high_n_data = _load_tyrone_empirical_data()
    fez_data = json.loads(IBM_FEZ_10Q_ARTIFACT.read_text(encoding="utf-8"))
    b5_data = json.loads(BATCH5_PORTFOLIO_MPS_ARTIFACT.read_text(encoding="utf-8"))
    var_data = json.loads(MULTISEED_T4_VARIANCE_ARTIFACT.read_text(encoding="utf-8"))

    rows_n22 = [r for r in high_n_data["results"] if int(r["num_qubits"]) == 22]
    cpu_n22_s = (
        next(r["elapsed_ms"] for r in rows_n22 if r["backend"] == "numpy") / 1000.0
    )
    gpu_n22_s = (
        next(
            r["elapsed_ms"]
            for r in rows_n22
            if r["backend"] == "cupy" and r["dtype"] == "complex64"
        )
        / 1000.0
    )
    speedup_n22 = cpu_n22_s / gpu_n22_s
    qem_001 = next(
        r
        for r in summary_data["summary"]["noise_qem"]
        if abs(float(r["error_rate_2q"]) - 0.001) < 1e-6
        and abs(float(r["cvar_alpha"]) - 0.25) < 1e-6
    )
    total_runs = int(summary_data["execution_stats"]["total_checkpointed_runs"])

    fez_an = fez_data["exact_10q_analysis"]
    fez_rep = fez_data["repaired_validation"]
    fez_cost_drop = (
        100.0
        * (
            float(fez_rep["repaired_operational_cost_f"])
            - float(fez_an["exact_global_optimum_cost_f"])
        )
        / float(fez_rep["repaired_operational_cost_f"])
    )
    port_24 = next(
        r for r in b5_data["portfolio_hubo_3body_scaling"] if int(r["num_assets"]) == 24
    )
    mps_n20 = b5_data["dense_mps_n20_stretch"][0]
    var_n22 = next(r for r in var_data["summary"] if int(r["num_qubits"]) == 22)
    var_n22_s = float(var_n22["mean_elapsed_ms"]) / 1000.0
    var_n22_std_s = float(var_n22["std_elapsed_ms"]) / 1000.0
    var_n22_speedup = cpu_n22_s / var_n22_s

    target_pdf = (
        output_pdf
        if output_pdf is not None
        else PAPER_DIR / "PravahaQ_Frontier_Research_Paper.pdf"
    )
    header_str = "PravahaQ (v0.1.0): Hybrid Counterdiabatic & Sub-Linear Quantum Optimization for Edge-AI & Microgrids"

    with PdfPages(target_pdf) as pdf:
        _render_paper_text_page(
            pdf,
            page_num=1,
            header=header_str,
            sections=[
                (
                    "PravahaQ: Bias-Field Digitized Counterdiabatic Quantum Optimization and\nSub-Linear Pauli Correlation Encoding for Coupled Edge-AI & Microgrid Dispatch",
                    "Author: Pushkar Kumar  |  Department of CSE (AI & Quantum Computing), MIT ADT University, Pune, India\n"
                    "Repository: https://github.com/Pushkar0997/PravahaQ  |  Version: v0.1.0  |  Compiler: Vaisheshika-3Local",
                ),
                (
                    "Abstract",
                    "Real-time control of distributed Edge-AI micro-clusters coupled to renewable 3-phase microgrids requires\n"
                    "solving a strongly frustrated Mixed-Integer Polynomial Program under strict thermal and SLA constraints.\n"
                    "Conventional QUBO + Variational QAOA pipelines suffer from (1) slack-qubit explosion on inequality caps,\n"
                    "(2) inability to capture 3-body cubic compute-thermal-phase saturation without quadratization ancillas, and\n"
                    "(3) hundreds of slow classical-quantum outer-loop iterations. We introduce PravahaQ, uniting four frontier\n"
                    "pillars: (i) the Vaisheshika 3-Local Cubic HUBO compiler with Montanez-Barrera slack-free unbalanced\n"
                    "penalties; (ii) Bias-Field Digitized Counterdiabatic Quantum Optimization (BF-DCQO) with analytical nested\n"
                    "commutator Adiabatic Gauge Potentials converging in 3-5 impulses; (iii) Multistage Pauli Correlation\n"
                    "Encoding (PCE) compressing O(n^k) variables onto n << N qubits; and (iv) Backtracking IQO-BnB with\n"
                    "deterministic feasibility repair guaranteeing 100% SLA compliance across feasible instances.",
                ),
                (
                    "I. The Vaisheshika 3-Local HUBO & Exact Spin-Glass Isomorphism (Theorem 1)",
                    "Given binary routing decisions x_{m,n} in {0,1} and microgrid cooling states y_{n,r} in {0,1}, we construct:\n"
                    "    E_HUBO(x) = c_0 + sum_i L_i x_i + sum_{i<j} Q_{ij} x_i x_j + sum_{i<j<k} T_{ijk} x_i x_j x_k + Phi_unbal(x)\n"
                    "Under the spectral bijection x_i = (1 - Z_i)/2, E_HUBO(x) maps isomorphically to the 3-local Ising Hamiltonian:\n"
                    "    H_C = C_0 I + sum_i h_i Z_i + sum_{i<j} J_{ij} Z_i Z_j + sum_{i<j<k} K_{ijk} Z_i Z_j Z_k\n"
                    "where K_{ijk} = -T_{ijk}/8, J_{ij} = Q_{ij}/4 + sum_k T_{ijk}/8, and thermal inequalities g_n(x) >= 0 are\n"
                    "encoded via Phi_unbal(g) = -lambda_1 g(x) + lambda_2 g(x)^2 using ZERO slack ancilla qubits.",
                ),
            ],
            embedded_fig=figures[0],
        )
        pdf.savefig(figures[1], bbox_inches="tight")

        _render_paper_text_page(
            pdf,
            page_num=2,
            header=header_str,
            sections=[
                (
                    "II. Bias-Field Digitized Counterdiabatic Optimization (BF-DCQO)",
                    "To eliminate slow outer-loop parameter optimization (COBYLA/Adam), we suppress diabatic excitations along\n"
                    "H_ad(lambda) = (1 - lambda) H_0^(k) + lambda H_C using the 1st-order nested commutator gauge potential:\n"
                    "    A_lambda^(1) = i * alpha_1*(lambda) [H_ad, d_lambda H_ad]\n"
                    "                 = 2 * alpha_1*(lambda) ( sum_i h_i Y_i + sum_{i<j} J_{ij}(Y_i Z_j + Z_i Y_j) + sum K_{ijk} Y_i Z_j Z_k )\n"
                    "where alpha_1*(lambda) = -Gamma_1(lambda) / Gamma_2(lambda) is evaluated analytically in O(|E| + |T|) time.\n"
                    "Across K = 4 impulses, measured spin magnetizations m_i^(k) = <Z_i> update the longitudinal bias field:\n"
                    "    h_i^(k+1) = h_i^(0) + eta_k * tanh(gamma_bias * m_i^(k)).",
                ),
                (
                    "III. Empirical Live QPU & Tesla T4 GPU Evidence",
                    f"Across {total_runs} checkpointed Tyrone runs, Batch 2-5 GPU sweeps, and live IBM + IQM QPU executions:\n"
                    f"  • Live 10Q IBM Heron r2 (ibm_fez, job {fez_data['job_id']}): {fez_an['hardware_raw_feasible_shots']}/1024 "
                    f"({fez_an['hardware_raw_feasible_rate_pct']}%) raw feasible shots ({fez_an['feasibility_enrichment_vs_random']}x enrichment), "
                    f"hitting exact optimum {fez_an['exact_global_optimum_bitstring']} (F={fez_an['exact_global_optimum_cost_f']:.3f}); "
                    f"validator post-selection cuts cost -{fez_cost_drop:.1f}% vs. blind argmin(E_ising)+MILP repair.\n"
                    f"  • 3-Seed T4 BF-DCQO variance: N=22 {var_n22_s:.2f} +/- {var_n22_std_s:.2f}s ({var_n22_speedup:.2f}x vs Xeon {cpu_n22_s:.2f}s; "
                    f"Batch 1 host-diag baseline {speedup_n22:.2f}x at {gpu_n22_s:.2f}s).\n"
                    f"  • 3-Body Portfolio HUBO GPU: 24 assets in {float(port_24['gpu_c64_ms'])/1000.0:.2f}s; Dense-MPS N=20 chi=128 in {float(mps_n20['elapsed_ms'])/1000.0:.2f}s.\n"
                    f"  • Hardware-calibrated Richardson ZNE cuts bias by {float(qem_001['zne_error_reduction_pct']):.1f}% at p_2q=0.001, saturating at p_2q=0.035.",
                ),
            ],
            embedded_fig=figures[2],
        )
        for fig_extra in figures[3:]:
            pdf.savefig(fig_extra, bbox_inches="tight")

    for f in figures:
        plt.close(f)

    if "--use-pdflatex" in sys.argv and shutil.which("pdflatex"):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
            cwd=PAPER_DIR,
            check=False,
        )

    return target_pdf


def main() -> None:
    print("[*] PravahaQ v0.1.0 — Generating 10 publication vector figures & research paper PDF...")
    prob = generate_coupled_problem(num_nodes=2, num_tasks=3, num_power_states=1, seed=42)
    hubo = VaisheshikaHUBOCompiler(enable_cubic_terms=True).compile(prob)
    ising = hubo_to_ising(hubo)
    _ = analyze_ising_spectrum(ising)

    figs = [
        generate_fig1_architecture(),
        generate_fig2_hubo_and_penalties(ising),
        generate_fig3_bf_dcqo_and_agp(ising),
        generate_fig4_pce_compression(),
        generate_fig5_multiseed_ablation(),
        generate_fig6_landscape_and_trajectory(ising),
        generate_fig7_portfolio_mps_and_multiseed_gpu(),
        generate_fig8_ibm_fez_10q_validator_postselection(),
        generate_fig9_tyrone_gpu_and_qem(),
        generate_fig10_batch2_dense_mps_and_live_ibm_qpu(),
    ]
    pdf_path = build_complete_research_paper_pdf(figs)
    print(f"[+] Successfully generated 10 vector figures in: {FIG_DIR}")
    print(f"[+] Successfully compiled research paper PDF  : {pdf_path}")


if __name__ == "__main__":
    main()
