import { CSSProperties, KeyboardEvent, useEffect, useRef, useState } from "react";
import { Activity, Check, Copy, Cpu, Layers, Scale } from "lucide-react";
import { AudienceMode } from "../types/engine";
import { Utility100qBenchmark, Utility100qIteration } from "../types/utility100q";

export interface Utility100qCardProps {
  benchmark: Utility100qBenchmark;
  audience: AudienceMode;
}

const TABULAR_STYLE: CSSProperties = {
  fontVariantNumeric: "tabular-nums",
};

function formatSignedDelta(value: number, digits = 3): string {
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(digits)}`;
}

function formatRatioPct(quantumVal: number, baselineVal: number): string {
  if (Math.abs(baselineVal) < 1e-12) {
    return "n/a";
  }
  const deltaPct = ((quantumVal - baselineVal) / Math.abs(baselineVal)) * 100;
  const prefix = deltaPct > 0 ? "+" : "";
  return `${prefix}${deltaPct.toFixed(2)}%`;
}

export function Utility100qCard({ benchmark, audience }: Utility100qCardProps) {
  const sortedIterations = [...benchmark.iterations].sort(
    (a, b) => a.iteration - b.iteration
  );
  const iter0: Utility100qIteration | undefined =
    sortedIterations.find((row) => row.iteration === 0) ?? sortedIterations[0];
  const iter1: Utility100qIteration | undefined =
    sortedIterations.find((row) => row.iteration === 1) ??
    sortedIterations[sortedIterations.length - 1];

  const [selectedIter, setSelectedIter] = useState<0 | 1>(iter1 && iter1 !== iter0 ? 1 : 0);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  if (!iter0) {
    return null;
  }

  const activeRun: Utility100qIteration =
    selectedIter === 1 && iter1 ? iter1 : iter0;
  const hasTwoIterations = Boolean(iter1 && iter1.iteration !== iter0.iteration);

  const handleCopy = (key: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedKey((current) => (current === key ? null : current));
    }, 1800);
  };

  const onToggleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!hasTwoIterations) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      setSelectedIter((prev) => (prev === 0 ? 1 : 0));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSelectedIter(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSelectedIter(1);
    }
  };

  const baselines = benchmark.classical_baselines;
  const mpsRuns = benchmark.mps_surrogate?.chi_runs ?? [];
  const bestMps =
    mpsRuns.length > 0
      ? mpsRuns.reduce((best, cur) => (cur.chi > best.chi ? cur : best), mpsRuns[0])
      : null;

  const cardinalityGap = activeRun.raw_mean_cardinality - benchmark.budget_k;
  const iter0CardErr = Math.abs(iter0.raw_mean_cardinality - benchmark.budget_k);
  const iter1CardErr = iter1
    ? Math.abs(iter1.raw_mean_cardinality - benchmark.budget_k)
    : iter0CardErr;
  const cardShiftTowardK = iter0CardErr - iter1CardErr;

  const comparisonRows: Array<{
    key: string;
    label: string;
    objective: number;
    sharpe: number | null;
    toneClass: "teal" | "amber" | "navy" | "crimson";
    note: string;
  }> = [
    {
      key: "quantum-active",
      label:
        activeRun.iteration === 0
          ? `${benchmark.num_qubits}Q Heron · Iter 0 (Pure CD)`
          : `${benchmark.num_qubits}Q Heron · Iter ${activeRun.iteration} (Bias-Field)`,
      objective: activeRun.repaired_best_objective,
      sharpe: activeRun.repaired_best_sharpe,
      toneClass: activeRun.iteration === 0 ? "amber" : "teal",
      note: `Repaired best (d_H = ${activeRun.mean_repair_hamming.toFixed(2)})`,
    },
    {
      key: "uniform",
      label: "Uniform Random (Repaired Best)",
      objective: baselines.uniform_random.repaired_best_objective,
      sharpe: null,
      toneClass: "navy",
      note: `Mean ${baselines.uniform_random.repaired_mean_objective.toFixed(4)}`,
    },
    {
      key: "greedy",
      label: "Greedy (Return / Vol)",
      objective: baselines.greedy_return_to_vol.objective_value,
      sharpe: baselines.greedy_return_to_vol.sharpe_proxy,
      toneClass: "navy",
      note: "Deterministic rank baseline",
    },
    {
      key: "sa",
      label: "Simulated Annealing",
      objective: baselines.simulated_annealing.best_objective,
      sharpe: baselines.simulated_annealing.sharpe_proxy,
      toneClass: "crimson",
      note: `${baselines.simulated_annealing.elapsed_ms.toFixed(1)} ms full covariance`,
    },
    {
      key: "highs",
      label: "HiGHS Linearized MILP",
      objective: baselines.highs_linearized_milp.objective_value,
      sharpe: baselines.highs_linearized_milp.sharpe_proxy,
      toneClass: "navy",
      note: `${baselines.highs_linearized_milp.elapsed_ms.toFixed(1)} ms linearized`,
    },
  ];

  if (bestMps) {
    comparisonRows.splice(1, 0, {
      key: "mps",
      label: `${benchmark.num_qubits}Q ${bestMps.backend} (MPS chi=${bestMps.chi})`,
      objective: bestMps.best_repaired_objective,
      sharpe: null,
      toneClass: "teal",
      note: `${bestMps.elapsed_s.toFixed(1)} s · ${bestMps.vram_mib.toFixed(0)} MiB`,
    });
  }

  const maxAbsObj = Math.max(
    ...comparisonRows.map((row) => Math.abs(row.objective)),
    1e-6
  );

  return (
    <section
      className="pq-hw-panel pq-fez-panel"
      aria-label={`${benchmark.num_qubits}-Qubit Live Portfolio Utility Benchmark`}
      style={{
        backgroundColor: "#FFFFFF",
        borderColor: "rgba(15, 23, 42, 0.08)",
      }}
    >
      {/* Header & Interactive Iteration Toggle */}
      <div className="pq-fez-head" style={{ flexWrap: "wrap", gap: "1rem" }}>
        <div style={{ minWidth: 0, flex: "1 1 320px" }}>
          <div
            className="pq-fez-title-row"
            style={{ display: "flex", flexWrap: "wrap", gap: "0.45rem" }}
          >
            <span className="pq-hw-vendor-pill ibm" translate="no">
              IBM {benchmark.num_qubits}Q · {benchmark.backend_name}
            </span>
            <span className="pq-hw-pill gpu" style={TABULAR_STYLE}>
              K = {benchmark.budget_k} Assets
            </span>
            <span
              className={`pq-hw-pill ${benchmark.is_fallback ? "warn" : "gpu"}`}
              translate="no"
            >
              {benchmark.is_fallback ? "Fallback Mode" : "Live QPU · is_fallback = false"}
            </span>
          </div>

          <h3 style={{ color: "#0F172A" }}>
            {audience === "plain"
              ? `${benchmark.num_qubits}-Asset Live IBM Heron r2 Portfolio Utility & Bias-Field Feedback`
              : `${benchmark.num_qubits}Q ${benchmark.backend_name} Portfolio HUBO Utility (${benchmark.hardware_metrics.native_edge_count} Edges, ${benchmark.hardware_metrics.native_triad_count} Triads)`}
          </h3>

          <p className="pq-hw-panel-sub" style={{ color: "#475569" }}>
            {audience === "plain"
              ? `Real ${benchmark.num_qubits}-qubit hardware samples compared honestly against Simulated Annealing and HiGHS MILP on the full covariance portfolio objective. Toggle between Iteration 0 and Iteration 1 to inspect how bias-field feedback pulls raw asset counts toward K = ${benchmark.budget_k}.`
              : `Schema ${benchmark.schema_version} · median_2q_error = ${benchmark.hardware_metrics.median_2q_error.toExponential(2)} · seed = ${benchmark.seed} · mode = ${benchmark.execution_mode}.`}
          </p>
        </div>

        <div
          className="pq-fez-toggle"
          role="tablist"
          aria-label="100-qubit bias-field iteration toggle"
          onKeyDown={onToggleKeyDown}
          style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}
        >
          <button
            type="button"
            role="tab"
            aria-selected={selectedIter === 0}
            className={`pq-fez-toggle-btn ${selectedIter === 0 ? "active warn" : ""}`}
            onClick={() => setSelectedIter(0)}
          >
            <Cpu
              size={14}
              strokeWidth={1.5}
              className="pq-icon"
              style={{ marginRight: "0.35rem" }}
              aria-hidden="true"
            />
            Iter 0 (Pure CD)
          </button>
          {hasTwoIterations && iter1 && (
            <button
              type="button"
              role="tab"
              aria-selected={selectedIter === 1}
              className={`pq-fez-toggle-btn ${selectedIter === 1 ? "active" : ""}`}
              onClick={() => setSelectedIter(1)}
            >
              <Activity
                size={14}
                strokeWidth={1.5}
                className="pq-icon"
                style={{ marginRight: "0.35rem" }}
                aria-hidden="true"
              />
              Iter 1 (Bias-Field Feedback)
            </button>
          )}
        </div>
      </div>

      {/* Verbatim Provenance & 1-Click Job ID Copy Bar */}
      <div
        className="pq-hw-provenance"
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "0.75rem",
          marginTop: "0.85rem",
          marginBottom: "1rem",
          padding: "0.65rem 0.85rem",
          backgroundColor: "#FAFAFA",
          borderRadius: "10px",
          border: "1px solid rgba(15, 23, 42, 0.08)",
        }}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
          <strong style={{ color: "#0F172A" }}>Iter 0 Job:</strong>
          <button
            type="button"
            className={`pq-job-copy-btn ${copiedKey === "iter0" ? "copied" : ""}`}
            onClick={() => handleCopy("iter0", iter0.job_id)}
            title={`Copy Iter 0 Job ID (${iter0.job_id})`}
            translate="no"
            style={TABULAR_STYLE}
          >
            <span>{iter0.job_id}</span>
            {copiedKey === "iter0" ? (
              <Check size={13} strokeWidth={1.5} className="pq-icon" aria-hidden="true" />
            ) : (
              <Copy size={13} strokeWidth={1.5} className="pq-icon" aria-hidden="true" />
            )}
          </button>
        </span>

        {hasTwoIterations && iter1 && (
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
            <strong style={{ color: "#0F172A" }}>Iter 1 Job:</strong>
            <button
              type="button"
              className={`pq-job-copy-btn ${copiedKey === "iter1" ? "copied" : ""}`}
              onClick={() => handleCopy("iter1", iter1.job_id)}
              title={`Copy Iter 1 Job ID (${iter1.job_id})`}
              translate="no"
              style={TABULAR_STYLE}
            >
              <span>{iter1.job_id}</span>
              {copiedKey === "iter1" ? (
                <Check size={13} strokeWidth={1.5} className="pq-icon" aria-hidden="true" />
              ) : (
                <Copy size={13} strokeWidth={1.5} className="pq-icon" aria-hidden="true" />
              )}
            </button>
          </span>
        )}
      </div>

      {/* Main Comparison Grid */}
      <div
        key={activeRun.iteration}
        className="pq-fez-compare-grid"
        aria-live="polite"
      >
        {/* Left: Active Iteration Telemetry & Cardinality Shift */}
        <div className={`pq-fez-card ${activeRun.iteration === 1 ? "is-selected" : "is-warn"}`}>
          <div className="pq-fez-card-kicker" style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <Layers size={14} strokeWidth={1.5} aria-hidden="true" />
            <span>
              {activeRun.iteration === 0
                ? "Iteration 0 · Pure Counterdiabatic Sampling"
                : "Iteration 1 · Closed-Loop Bias-Field Feedback"}
            </span>
          </div>

          <div
            className="pq-fez-stat-row"
            style={{ display: "flex", flexWrap: "wrap", gap: "1rem", justifyContent: "space-between" }}
          >
            <div>
              <div className="pq-hw-kpi-label">
                {audience === "plain" ? "Raw Avg. Assets Picked" : "Raw Mean Cardinality ⟨Σx_i⟩"}
              </div>
              <div
                className="pq-fez-cost-val"
                style={{
                  ...TABULAR_STYLE,
                  color: Math.abs(cardinalityGap) <= 2 ? "#0F766E" : "#D97706",
                }}
              >
                {activeRun.raw_mean_cardinality.toFixed(2)}
                <span style={{ fontSize: "0.85rem", fontWeight: 600, color: "#475569", marginLeft: "0.35rem" }}>
                  / K={benchmark.budget_k}
                </span>
              </div>
              <div className="pq-hw-kpi-sub" style={TABULAR_STYLE}>
                Offset {formatSignedDelta(cardinalityGap, 2)} · Exact-K raw rate{" "}
                {activeRun.raw_exact_k_rate_pct.toFixed(2)}%
              </div>
            </div>

            <div className="pq-fez-metric-col">
              <div className="pq-hw-kpi-label">
                {audience === "plain" ? "Best Repaired Objective" : "Repaired Full-Cov Objective"}
              </div>
              <div
                className="pq-fez-cost-val"
                style={{
                  ...TABULAR_STYLE,
                  color: activeRun.iteration === 1 ? "#0F766E" : "#0F172A",
                }}
              >
                {activeRun.repaired_best_objective.toFixed(4)}
              </div>
              <div className="pq-hw-kpi-sub" style={TABULAR_STYLE}>
                CVaR-10% {activeRun.repaired_cvar10_objective.toFixed(4)} · Mean{" "}
                {activeRun.repaired_mean_objective.toFixed(4)}
              </div>
            </div>
          </div>

          <div className="pq-fez-energy-box" style={TABULAR_STYLE}>
            <div className="pq-fez-energy-row">
              <span>{audience === "plain" ? "Portfolio Sharpe / Return / Vol" : "Repaired Sharpe / μ / σ"}</span>
              <strong>
                {activeRun.repaired_best_sharpe.toFixed(3)} ·{" "}
                {(activeRun.repaired_best_return * 100).toFixed(2)}% /{" "}
                {(activeRun.repaired_best_vol * 100).toFixed(2)}%
              </strong>
            </div>
            <div className="pq-fez-energy-row">
              <span>{audience === "plain" ? "Circuit & Repair Effort" : "Depth / 2Q Gates / Mean d_H"}</span>
              <strong>
                {activeRun.transpiled_depth} depth · {activeRun.transpiled_2q_gates} 2Q ·{" "}
                {activeRun.mean_repair_hamming.toFixed(2)} flips
              </strong>
            </div>
            <div className="pq-fez-energy-row">
              <span>{audience === "plain" ? "Lagrange Multiplier & Runtime" : "Lagrange μ / Shots / Elapsed"}</span>
              <strong>
                μ={activeRun.lagrange_mu.toFixed(3)} · {activeRun.shots.toLocaleString()} shots ·{" "}
                {activeRun.elapsed_s.toFixed(2)}s
              </strong>
            </div>
          </div>

          <p className="pq-fez-explain" style={{ color: "#475569" }}>
            {hasTwoIterations && iter1
              ? audience === "plain"
                ? `Moving from Iteration 0 (${iter0.raw_mean_cardinality.toFixed(2)} assets) to Iteration 1 (${iter1.raw_mean_cardinality.toFixed(2)} assets) trims the raw cardinality error toward K=${benchmark.budget_k} by ${cardShiftTowardK.toFixed(2)} assets and shifts the repaired objective from ${iter0.repaired_best_objective.toFixed(4)} to ${iter1.repaired_best_objective.toFixed(4)}.`
                : `Bias-field feedback (μ: ${iter0.lagrange_mu.toFixed(3)} → ${iter1.lagrange_mu.toFixed(3)}) reduces |⟨Σx_i⟩ - K| by ${cardShiftTowardK.toFixed(2)} and mean Hamming repair from ${iter0.mean_repair_hamming.toFixed(2)} to ${iter1.mean_repair_hamming.toFixed(2)}, while honest classical gaps remain ${formatRatioPct(activeRun.repaired_best_objective, baselines.simulated_annealing.best_objective)} vs SA and ${formatRatioPct(activeRun.repaired_best_objective, baselines.highs_linearized_milp.objective_value)} vs HiGHS.`
              : `Single-iteration ${benchmark.num_qubits}Q run on ${benchmark.backend_name} (${activeRun.shots.toLocaleString()} shots, ${activeRun.transpiled_2q_gates} 2Q gates).`}
          </p>
        </div>

        {/* Right: Honest Full-Covariance Classical Baseline Comparison */}
        <div className="pq-fez-visual-col">
          <div className="pq-fez-mini-block">
            <div
              className="pq-hw-kpi-label"
              style={{
                marginBottom: "0.65rem",
                display: "flex",
                alignItems: "center",
                gap: "0.35rem",
              }}
            >
              <Scale size={14} strokeWidth={1.5} aria-hidden="true" />
              <span>Honest Full-Covariance Comparison (Active Iter vs. Classical)</span>
            </div>

            <div className="pq-hw-bar-list">
              {comparisonRows.map((row) => {
                const widthPct = Math.max(
                  6,
                  Math.min(100, (Math.abs(row.objective) / maxAbsObj) * 100)
                );
                return (
                  <div
                    key={row.key}
                    className="pq-hw-bar-row pq-fez-bar-row"
                    style={{ alignItems: "center" }}
                  >
                    <span className="pq-hw-bar-label" title={row.note}>
                      {row.label}
                    </span>
                    <div className="pq-hw-bar-track">
                      <div
                        className={`pq-hw-bar-fill ${row.toneClass}`}
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                    <span className="pq-hw-bar-val" style={TABULAR_STYLE}>
                      <strong>{row.objective.toFixed(4)}</strong>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div
            className="pq-hw-table-wrap"
            style={{ overflowX: "auto", marginTop: "0.85rem" }}
          >
            <table
              className="pq-hw-table"
              style={{ width: "100%", borderCollapse: "collapse", ...TABULAR_STYLE }}
            >
              <thead>
                <tr>
                  <th style={{ textAlign: "left" }}>Solver</th>
                  <th style={{ textAlign: "right" }}>Objective</th>
                  <th style={{ textAlign: "right" }}>Sharpe</th>
                  <th style={{ textAlign: "right" }}>vs. Active QPU</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Simulated Annealing</td>
                  <td style={{ textAlign: "right" }}>
                    {baselines.simulated_annealing.best_objective.toFixed(4)}
                  </td>
                  <td style={{ textAlign: "right" }}>
                    {baselines.simulated_annealing.sharpe_proxy.toFixed(3)}
                  </td>
                  <td style={{ textAlign: "right", color: "#BE123C" }}>
                    {formatRatioPct(
                      activeRun.repaired_best_objective,
                      baselines.simulated_annealing.best_objective
                    )}
                  </td>
                </tr>
                <tr>
                  <td>HiGHS Linearized MILP</td>
                  <td style={{ textAlign: "right" }}>
                    {baselines.highs_linearized_milp.objective_value.toFixed(4)}
                  </td>
                  <td style={{ textAlign: "right" }}>
                    {baselines.highs_linearized_milp.sharpe_proxy.toFixed(3)}
                  </td>
                  <td style={{ textAlign: "right", color: "#0F172A" }}>
                    {formatRatioPct(
                      activeRun.repaired_best_objective,
                      baselines.highs_linearized_milp.objective_value
                    )}
                  </td>
                </tr>
                <tr>
                  <td>Greedy (Return / Vol)</td>
                  <td style={{ textAlign: "right" }}>
                    {baselines.greedy_return_to_vol.objective_value.toFixed(4)}
                  </td>
                  <td style={{ textAlign: "right" }}>
                    {baselines.greedy_return_to_vol.sharpe_proxy.toFixed(3)}
                  </td>
                  <td style={{ textAlign: "right", color: "#0F766E" }}>
                    {formatRatioPct(
                      activeRun.repaired_best_objective,
                      baselines.greedy_return_to_vol.objective_value
                    )}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
