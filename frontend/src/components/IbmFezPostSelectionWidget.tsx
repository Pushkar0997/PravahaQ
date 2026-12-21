import { KeyboardEvent, useState } from "react";
import { AlertTriangle, ShieldCheck } from "lucide-react";
import { AudienceMode, VerifiedIbmFez10qRun } from "../types/engine";

interface IbmFezPostSelectionWidgetProps {
  fez: VerifiedIbmFez10qRun;
  audience: AudienceMode;
}

type SelectionMode = "validator" | "blind";

export function IbmFezPostSelectionWidget({
  fez,
  audience,
}: IbmFezPostSelectionWidgetProps) {
  const [mode, setMode] = useState<SelectionMode>("validator");
  const isValidator = mode === "validator";

  const onModeKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      setMode((prev) => (prev === "validator" ? "blind" : "validator"));
    } else if (e.key === "Home") {
      e.preventDefault();
      setMode("validator");
    } else if (e.key === "End") {
      e.preventDefault();
      setMode("blind");
    }
  };

  const blind = fez.blindSelection;
  const post = fez.validatorPostSelection;

  const blindCost = blind.repairedOperationalCostF;
  const validatorCost = post.operationalCostF;
  const maxCost = Math.max(blindCost, validatorCost, 1);

  return (
    <div className="pq-hw-panel pq-fez-panel">
      <div className="pq-fez-head">
        <div>
          <div className="pq-fez-title-row">
            <span className="pq-hw-vendor-pill ibm">
              IBM 10Q · {fez.backend} ({fez.artifactDate})
            </span>
            <span className="pq-hw-pill gpu">
              {fez.feasibilityEnrichmentVsRandom.toFixed(2)}× Feasibility Enrichment
            </span>
            <span className="pq-hw-pill gpu">
              -{post.costReductionPctVsBlind.toFixed(1)}% Operational Cost
            </span>
          </div>
          <h3>
            {audience === "plain"
              ? "10-Qubit Live IBM Heron r2: Why Checking Feasibility Beats Picking Lowest Energy"
              : "10Q ibm_fez Post-Selection vs. Blind argmin(E_ising) + MILP Repair (2N-3T-2R)"}
          </h3>
          <p className="pq-hw-panel-sub">
            {audience === "plain"
              ? `Job ${fez.jobId} (${fez.shots.toLocaleString()} shots, is_fallback = false): only ${fez.totalFeasibleStates}/${fez.hilbertDim} (${fez.randomFeasibleRatePct.toFixed(2)}%) possible bitstrings are valid schedules, yet ${fez.backend} sampled ${fez.hardwareRawFeasibleShots}/${fez.shots} (${fez.hardwareRawFeasibleRatePct.toFixed(2)}%) raw valid shots across ${fez.distinctFeasibleStatesSampled}/${fez.totalFeasibleStates} distinct valid states.`
              : `Job ${fez.jobId} (${fez.shots} shots, ${fez.transpiled2qGates} 2Q gates, depth ${fez.transpiledDepth}, median_2q_error = ${fez.median2qError}): raw feasible rate ${fez.hardwareRawFeasibleShots}/${fez.shots} (${fez.hardwareRawFeasibleRatePct.toFixed(2)}%) vs ${fez.totalFeasibleStates}/${fez.hilbertDim} (${fez.randomFeasibleRatePct.toFixed(2)}%) uniform (${fez.feasibilityEnrichmentVsRandom.toFixed(2)}× enrichment, ${fez.distinctFeasibleStatesSampled}/${fez.totalFeasibleStates} feasible states hit).`}
          </p>
        </div>

        <div
          className="pq-fez-toggle"
          role="tablist"
          aria-label="ibm_fez 10Q bitstring selection strategy"
          onKeyDown={onModeKeyDown}
        >
          <button
            type="button"
            role="tab"
            aria-selected={isValidator}
            className={`pq-fez-toggle-btn ${isValidator ? "active" : ""}`}
            onClick={() => setMode("validator")}
          >
            <ShieldCheck size={14} strokeWidth={1.75} className="pq-icon" style={{ marginRight: "0.35rem" }} aria-hidden="true" />
            Validator Post-Selection (-{post.costReductionPctVsBlind.toFixed(1)}%)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={!isValidator}
            className={`pq-fez-toggle-btn ${!isValidator ? "active warn" : ""}`}
            onClick={() => setMode("blind")}
          >
            <AlertTriangle size={14} strokeWidth={1.75} className="pq-icon" style={{ marginRight: "0.35rem" }} aria-hidden="true" />
            Blind argmin(E_ising) + MILP
          </button>
        </div>
      </div>

      {/* Interactive Mode Detail Grid */}
      <div
        key={mode}
        className="pq-fez-compare-grid pq-panel-enter"
        aria-live="polite"
      >
        <div className={`pq-fez-card ${isValidator ? "is-selected" : "is-warn"}`}>
          <div className="pq-fez-card-kicker">
            {isValidator
              ? "Active Strategy · Deterministic Validator Filter"
              : "Active Strategy · Blind Ising Minimum + Repair"}
          </div>
          <div className="pq-fez-stat-row">
            <div>
              <div className="pq-hw-kpi-label">Selected Raw Bitstring</div>
              <div className="pq-fez-bitstring">
                <code translate="no">{isValidator ? post.bitstring : blind.bitstring}</code>
              </div>
              <div className="pq-hw-kpi-sub">
                {isValidator
                  ? `Exact #1 global optimum (${post.rawHits} raw shots; #2 "${post.secondOptimumBitstring}" hit ${post.secondOptimumRawHits} shots, F = ${post.secondOptimumCostF.toFixed(6)})`
                  : `Raw infeasible (${blind.rawHits} shots) -> MILP repaired to "${blind.repairedBitstring}"`}
              </div>
            </div>

            <div className="pq-fez-metric-col">
              <div className="pq-hw-kpi-label">Operational Cost F(x)</div>
              <div
                className="pq-fez-cost-val"
                style={{ color: isValidator ? "var(--accent)" : "var(--rose)" }}
              >
                {isValidator ? validatorCost.toFixed(3) : blindCost.toFixed(3)}
              </div>
              <div className="pq-hw-kpi-sub">
                {isValidator
                  ? `Exact: ${validatorCost.toFixed(6)} · Hamming ${post.hammingRepairDistance}`
                  : `Repaired: ${blindCost.toFixed(6)} · Hamming ${blind.hammingRepairDistance}`}
              </div>
            </div>
          </div>

          <div className="pq-fez-energy-box">
            <div className="pq-fez-energy-row">
              <span>Unbalanced Ising Energy E_ising</span>
              <strong>
                {isValidator
                  ? post.isingEnergy.toFixed(3)
                  : blind.isingEnergy.toFixed(3)}
              </strong>
            </div>
            <div className="pq-fez-energy-row">
              <span>Raw Constraint Validity</span>
              <span
                className={`pq-hw-pill ${isValidator ? "gpu" : "warn"}`}
              >
                {isValidator ? "VALID (0 Flips)" : "INVALID (Repaired +2 Flips)"}
              </span>
            </div>
          </div>

          <p className="pq-fez-explain">
            {isValidator
              ? audience === "plain"
                ? `Filtering the 1,024 hardware shots through PravahaQ's independent validator immediately surfaces the exact global optimum "${post.bitstring}" (F = ${validatorCost.toFixed(3)}), cutting real operational cost by ${post.costReductionPctVsBlind.toFixed(1)}% compared to blind Ising selection (${blindCost.toFixed(3)}).`
                : `Because unbalanced quadratic penalties place infeasible "${blind.bitstring}" (E_ising = ${blind.isingEnergy.toFixed(3)}) below true optimum "${post.bitstring}" (E_ising = ${post.isingEnergy.toFixed(3)}), deterministic post-selection over valid hardware shots directly recovers F = ${validatorCost.toFixed(6)} (-${post.costReductionPctVsBlind.toFixed(1)}% vs ${blindCost.toFixed(6)}).`
              : audience === "plain"
                ? `Picking the bitstring with the lowest mathematical penalty score ("${blind.bitstring}", E = ${blind.isingEnergy.toFixed(3)}) selects an invalid schedule. Repairing it produces "${blind.repairedBitstring}" at cost ${blindCost.toFixed(3)} — missing the exact ${validatorCost.toFixed(3)} optimum already present in the same hardware shots.`
                : `Blind argmin(E_ising) picks infeasible "${blind.bitstring}" (E_ising = ${blind.isingEnergy.toFixed(3)} < ${post.isingEnergy.toFixed(3)}). Minimum-Hamming MILP repair (d_H = ${blind.hammingRepairDistance}) yields "${blind.repairedBitstring}" with F = ${blindCost.toFixed(6)}, leaving a +${(blindCost - validatorCost).toFixed(3)} cost gap vs. validator-filtered post-selection.`}
          </p>
        </div>

        {/* Side-by-Side Visual Bars: Cost Comparison + Feasibility Enrichment */}
        <div className="pq-fez-visual-col">
          <div className="pq-fez-mini-block">
            <div className="pq-hw-kpi-label" style={{ marginBottom: "0.55rem" }}>
              Operational Cost F(x) — Lower Is Better
            </div>
            <div className="pq-hw-bar-list">
              <div className="pq-hw-bar-row pq-fez-bar-row">
                <span className="pq-hw-bar-label">Validator</span>
                <div className="pq-hw-bar-track">
                  <div
                    className="pq-hw-bar-fill teal"
                    style={{ width: `${(validatorCost / maxCost) * 100}%` }}
                  />
                </div>
                <span className="pq-hw-bar-val">
                  <strong>{validatorCost.toFixed(3)}</strong>
                </span>
              </div>
              <div className="pq-hw-bar-row pq-fez-bar-row">
                <span className="pq-hw-bar-label">Blind+MILP</span>
                <div className="pq-hw-bar-track">
                  <div
                    className="pq-hw-bar-fill crimson"
                    style={{ width: `${(blindCost / maxCost) * 100}%` }}
                  />
                </div>
                <span className="pq-hw-bar-val">{blindCost.toFixed(3)}</span>
              </div>
            </div>
          </div>

          <div className="pq-fez-mini-block">
            <div className="pq-hw-kpi-label" style={{ marginBottom: "0.55rem" }}>
              Raw Feasible Shot Rate (10Q Space = 1,024 States)
            </div>
            <div className="pq-hw-bar-list">
              <div className="pq-hw-bar-row pq-fez-bar-row">
                <span className="pq-hw-bar-label">ibm_fez</span>
                <div className="pq-hw-bar-track">
                  <div
                    className="pq-hw-bar-fill teal"
                    style={{ width: `${Math.min(100, fez.hardwareRawFeasibleRatePct * 7)}%` }}
                  />
                </div>
                <span className="pq-hw-bar-val">
                  <strong>{fez.hardwareRawFeasibleRatePct.toFixed(2)}%</strong>
                </span>
              </div>
              <div className="pq-hw-bar-row pq-fez-bar-row">
                <span className="pq-hw-bar-label">Uniform</span>
                <div className="pq-hw-bar-track">
                  <div
                    className="pq-hw-bar-fill navy"
                    style={{ width: `${Math.min(100, fez.randomFeasibleRatePct * 7)}%` }}
                  />
                </div>
                <span className="pq-hw-bar-val">
                  {fez.randomFeasibleRatePct.toFixed(2)}%
                </span>
              </div>
            </div>
            <div className="pq-hw-kpi-sub" style={{ marginTop: "0.45rem" }}>
              {fez.hardwareRawFeasibleShots}/{fez.shots} feasible shots vs {fez.totalFeasibleStates}/{fez.hilbertDim} uniform ({fez.feasibilityEnrichmentVsRandom.toFixed(2)}× enrichment across {fez.distinctFeasibleStatesSampled}/{fez.totalFeasibleStates} valid states).
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
