export interface Utility100qHardwareMetrics {
  median_2q_error: number;
  native_edge_count: number;
  native_triad_count: number;
}

export interface Utility100qIteration {
  iteration: number;
  job_id: string;
  shots: number;
  transpiled_depth: number;
  transpiled_2q_gates: number;
  lagrange_mu: number;
  raw_mean_cardinality: number;
  raw_exact_k_rate_pct: number;
  raw_best_objective: number;
  raw_mean_objective: number;
  raw_cvar10_objective: number;
  repaired_best_objective: number;
  repaired_mean_objective: number;
  repaired_cvar10_objective: number;
  repaired_best_return: number;
  repaired_best_vol: number;
  repaired_best_sharpe: number;
  mean_repair_hamming: number;
  elapsed_s: number;
}

export interface Utility100qUniformRandomBaseline {
  repaired_mean_objective: number;
  repaired_best_objective: number;
}

export interface Utility100qGreedyBaseline {
  objective_value: number;
  sharpe_proxy: number;
}

export interface Utility100qSimulatedAnnealingBaseline {
  best_objective: number;
  mean_objective: number;
  sharpe_proxy: number;
  elapsed_ms: number;
}

export interface Utility100qHighsMilpBaseline {
  objective_value: number;
  sharpe_proxy: number;
  elapsed_ms: number;
}

export interface Utility100qClassicalBaselines {
  uniform_random: Utility100qUniformRandomBaseline;
  greedy_return_to_vol: Utility100qGreedyBaseline;
  simulated_annealing: Utility100qSimulatedAnnealingBaseline;
  highs_linearized_milp: Utility100qHighsMilpBaseline;
}

export interface Utility100qMpsChiRun {
  chi: number;
  backend: string;
  elapsed_s: number;
  vram_mib: number;
  truncation_error: number;
  best_repaired_objective: number;
}

export interface Utility100qMpsSurrogate {
  chi_runs: Utility100qMpsChiRun[];
}

export interface Utility100qBenchmark {
  schema_version: "pravahaq.utility_100q_portfolio.v1";
  timestamp_utc: string;
  execution_mode: string;
  is_fallback: boolean;
  backend_name: string;
  num_qubits: number;
  budget_k: number;
  seed: number;
  hardware_metrics: Utility100qHardwareMetrics;
  iterations: Utility100qIteration[];
  classical_baselines: Utility100qClassicalBaselines;
  mps_surrogate?: Utility100qMpsSurrogate | null;
}
