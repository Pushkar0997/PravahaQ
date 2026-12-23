import { useState } from "react";
import { ArrowRight, Check, Copy, Terminal } from "lucide-react";
import { AudienceMode, HardwareProofTab, WorkspaceView } from "../types/engine";

export interface PipelineStageDetail {
  id: number;
  tag: string;
  plainTitle: string;
  techTitle: string;
  plainDesc: string;
  techDesc: string;
  plainInput: string;
  techInput: string;
  plainTransform: string;
  techTransform: string;
  plainOutput: string;
  techOutput: string;
  artifactSnippet: string;
  ctaLabel: string;
  targetView: WorkspaceView;
  targetHwTab?: HardwareProofTab;
}

export const PIPELINE_STAGE_DETAILS: PipelineStageDetail[] = [
  {
    id: 0,
    tag: "Formulation",
    plainTitle: "Map Objectives & Limits",
    techTitle: "HUBO to Ising Spin Glass",
    plainDesc:
      "Translates server heat caps, portfolio budgets, or graph cuts into one unified optimization problem.",
    techDesc:
      "Compiles mode-dependent linear capacities, budget caps, and 3-body cubic terms into an exact Ising Hamiltonian.",
    plainInput:
      "Server power tariffs, thermal ceilings, task deadlines, or asset return/risk tables with sector caps.",
    techInput:
      "Constrained binary objective F(x) with slack-free unbalanced penalties (lambda1, lambda2) and 3-body cubic sector triads.",
    plainTransform:
      "Converts hard business rules and multi-way interactions into a single energy landscape where lower energy marks cheaper schedules.",
    techTransform:
      "Compiles QUBO/HUBO directly to H_C = sum_i h_i Z_i + sum J_ij Z_i Z_j + sum K_ijk Z_i Z_j Z_k without auxiliary slack qubits.",
    plainOutput:
      "A compact problem representation ready for exact GPU search, tensor-network simulation, or real QPU circuits.",
    techOutput:
      "Canonical Ising Hamiltonian + exact variable-to-qubit map (supports Edge-AI, 24-asset 3-body Portfolio, Max-Cut, or custom JSON).",
    artifactSnippet:
      "pravaha-q optimize --domain portfolio --assets 6 --budget 3 --algorithm bf_dcqo",
    ctaLabel: "Try Interactive Playground",
    targetView: "playground",
  },
  {
    id: 1,
    tag: "Search",
    plainTitle: "Quantum & GPU Search",
    techTitle: "BF-DCQO / PCE / MPS",
    plainDesc:
      "Explores thousands of discrete combinations in parallel using counterdiabatic impulses or tensor networks.",
    techDesc:
      "Runs counterdiabatic bias-field impulses, sub-linear Pauli Correlation Encoding, or O(N χ³) MPS chain sampling.",
    plainInput:
      "The compiled energy landscape plus your target compute budget (local CPU, NVIDIA GPU, or real QPU).",
    techInput:
      "Ising Hamiltonian H_C with automatic backend routing: CuPy complex64 statevector, Dense-MPS (χ ≥ 64 → GPU), or Multistage PCE.",
    plainTransform:
      "Uses short counterdiabatic quantum impulses to steer probability mass toward low-cost states without deep circuit noise.",
    techTransform:
      "On-device xp diagonal BF-DCQO impulses, analytical adjoint L-BFGS-B Multistage PCE (48V → 6Q), or O(N χ³) SVD MPS sweeps.",
    plainOutput:
      "Ranked candidate bitstrings measured in seconds: 23.67× faster on Tesla T4 at N=22 and 24-asset 3-body portfolios in 38.80s.",
    techOutput:
      "Verified T4 telemetry: N=22 1.46 ± 0.01s (0.68% CV, 23.67× vs Xeon), N=27 (134.22M amps) in 63.23s, N=20 χ=128 MPS in 68.60s.",
    artifactSnippet:
      "N=22 BF-DCQO: 1.46 ± 0.01s (23.67× T4) | 24A 3-Body Portfolio: 38.80s (1.06 GiB)",
    ctaLabel: "Inspect Tesla T4 GPU Proof",
    targetView: "hardware",
    targetHwTab: "gpu",
  },
  {
    id: 2,
    tag: "Compiler & QEM",
    plainTitle: "Trim Work & Filter Noise",
    techTitle: "Paulihedral IR & Folded ZNE",
    plainDesc:
      "Removes redundant quantum operations automatically and estimates noise-free results within hardware limits.",
    techDesc:
      "Applies statevector-preserving CX cancellation on QuantumCircuitIR plus unitary-folded ZNE and CVaR tail filtering.",
    plainInput:
      "Raw quantum circuit instructions targeting superconducting Heavy-Hex (IBM) or Square-Lattice (IQM) chips.",
    techInput:
      "Canonical QuantumCircuitIR with Paulihedral 2Q/3Q gate blocks compiled across Qiskit, PennyLane, or Cirq emitters.",
    plainTransform:
      "Cancels adjacent two-qubit gates algebraically and extrapolates folded noise scales (c = 1, 3, 5 → 0) while reporting honest saturation limits.",
    techTransform:
      "Statevector-verified CX cancellation + Richardson ZNE + CVaR_0.25 tail filtering under depolarizing + T1/T2 + readout noise.",
    plainOutput:
      "Shorter hardware circuits (-39.8% depth on IQM Garnet vs Heavy-Hex) and -73.1% noise bias reduction at p_2Q = 0.001.",
    techOutput:
      "IQM Garnet: depth 145, 91 2Q gates (#1 mode 9.38%); ZNE p_2Q=0.001: 19.540 → 17.701 (-73.1%), honest saturation at p_2Q=0.035.",
    artifactSnippet:
      "ZNE (p_2Q=0.005): 22.691 raw → 19.734 Richardson ZNE (-52.2% bias)",
    ctaLabel: "Inspect ZNE Noise Limits",
    targetView: "hardware",
    targetHwTab: "zne",
  },
  {
    id: 3,
    tag: "Verification",
    plainTitle: "Mathematical Safety Net",
    techTitle: "Constrained MILP Repair",
    plainDesc:
      "Double-checks every schedule before deployment. Fixes minor violations or honestly rejects impossible overloads.",
    techDesc:
      "Independent ScheduleValidator + scipy.optimize.milp minimum-Hamming projection; returns PROVEN_INFEASIBLE on overload.",
    plainInput:
      "Raw bitstring samples returned by IBM/IQM hardware or classical/GPU simulators.",
    techInput:
      "Measured shot histogram {x: counts} evaluated against exact hard constraints (never trusting unbalanced Ising penalty energy alone).",
    plainTransform:
      "Filters valid hardware shots first to avoid false energy traps, then applies minimum-flip MILP projection only when needed.",
    techTransform:
      "Deterministic validator-filtered post-selection + scipy.optimize.milp projection; certifies PROVEN_INFEASIBLE if no feasible state exists.",
    plainOutput:
      "100% valid schedules across all 20 ablation configs and -37.0% lower cost on live 10Q ibm_fez vs blind energy selection.",
    techOutput:
      "ibm_fez 10Q (dcd696co4aoc73fh4c60): 4.15x feasibility enrichment, direct global optimum 0101011001 (F=6.367 vs blind 10.107, -37.0%).",
    artifactSnippet:
      "ibm_fez 10Q: Validator post-selection 0101011001 (F=6.367) vs Blind 0101011010 (repaired F=10.107)",
    ctaLabel: "Inspect ibm_fez Post-Selection",
    targetView: "hardware",
    targetHwTab: "qpu",
  },
];

interface PipelineStageInspectorProps {
  activeStep: number;
  audience: AudienceMode;
  onNavigate: (view: WorkspaceView, hwTab?: HardwareProofTab) => void;
}

export function PipelineStageInspector({
  activeStep,
  audience,
  onNavigate,
}: PipelineStageInspectorProps) {
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const stage =
    PIPELINE_STAGE_DETAILS[activeStep] ?? PIPELINE_STAGE_DETAILS[0];

  const handleCopySnippet = () => {
    navigator.clipboard?.writeText(stage.artifactSnippet);
    setCopiedId(stage.id);
    window.setTimeout(() => {
      setCopiedId((current) => (current === stage.id ? null : current));
    }, 1500);
  };

  return (
    <div
      key={stage.id}
      className="pq-stage-inspector pq-panel-enter"
      aria-live="polite"
    >
      <div className="pq-stage-inspector-head">
        <div>
          <div className="pq-stage-inspector-kicker">
            <span>Stage {stage.id + 1}</span>
            <span>·</span>
            <span>{stage.tag}</span>
          </div>
          <h3>{audience === "plain" ? stage.plainTitle : stage.techTitle}</h3>
        </div>

        <div className="pq-stage-inspector-actions">
          <button
            type="button"
            className="pq-btn-primary pq-btn-sm"
            onClick={() => onNavigate(stage.targetView, stage.targetHwTab)}
          >
            <span>{stage.ctaLabel}</span>
            <ArrowRight size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
          </button>
          <button
            type="button"
            className="pq-btn-secondary pq-btn-sm"
            onClick={() => onNavigate("quickstart")}
          >
            <Terminal size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
            <span>Run CLI Locally</span>
          </button>
        </div>
      </div>

      <div className="pq-stage-flow-grid">
        <div className="pq-stage-cell">
          <div className="pq-stage-cell-label">1. Input</div>
          <p>{audience === "plain" ? stage.plainInput : stage.techInput}</p>
        </div>
        <div className="pq-stage-cell">
          <div className="pq-stage-cell-label">
            2. {audience === "plain" ? "Transformation" : "Physical / Math Step"}
          </div>
          <p>
            {audience === "plain" ? stage.plainTransform : stage.techTransform}
          </p>
        </div>
        <div className="pq-stage-cell highlight">
          <div className="pq-stage-cell-label">3. Verified Output</div>
          <p>{audience === "plain" ? stage.plainOutput : stage.techOutput}</p>
        </div>
      </div>

      <div className="pq-stage-artifact-bar">
        <div className="pq-stage-artifact-content">
          <span className="pq-stage-artifact-tag">Verified Reference</span>
          <code translate="no">{stage.artifactSnippet}</code>
        </div>
        <button
          type="button"
          className="pq-copy-btn dark"
          onClick={handleCopySnippet}
          aria-label="Copy verified reference"
        >
          {copiedId === stage.id ? (
            <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
          ) : (
            <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
          )}
          <span>{copiedId === stage.id ? "Copied" : "Copy"}</span>
        </button>
      </div>
    </div>
  );
}
