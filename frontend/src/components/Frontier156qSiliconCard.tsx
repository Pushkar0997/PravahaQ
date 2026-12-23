import { CSSProperties, useState } from "react";
import { Activity, Cpu, Layers, ShieldCheck } from "lucide-react";
import { AudienceMode } from "../types/engine";
import { Frontier156qSiliconDataset } from "../data/verifiedHardwareBenchmarks";

interface Frontier156qSiliconCardProps {
  data: Frontier156qSiliconDataset;
  audience: AudienceMode;
}

type SiliconSubView = "fullchip" | "pce12q" | "mitigation";

const TABULAR: CSSProperties = { fontVariantNumeric: "tabular-nums" };

export function Frontier156qSiliconCard({ data, audience }: Frontier156qSiliconCardProps) {
  const [subView, setSubView] = useState<SiliconSubView>("fullchip");
  const { sp500_100q: s100, sp500_156q_full_chip: s156, pce_12q_156assets: pce, liveMitigation: mit } = data;

  return (
    <section
      className="pq-card"
      aria-label="Live IBM Kingston 156-Qubit Real S&P-500 Silicon Verification"
      style={{ marginBottom: "1.25rem", borderColor: "#0f766e" }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "flex-start",
          justifyContent: "space-between",
          gap: "0.75rem",
          marginBottom: "1rem",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
            <span className="pq-hw-pill gpu">LIVE SILICON · 100% OF CHIP</span>
            <span
              style={{
                fontSize: "0.75rem",
                fontFamily: "var(--font-mono)",
                color: "var(--text-secondary)",
              }}
            >
              {data.backend} · 156Q Heron r2 · {data.median2qErrorPct.toFixed(3)}% 2Q err · 0 SWAPs
            </span>
          </div>
          <h3 style={{ margin: "0.45rem 0 0.25rem", fontSize: "1.12rem", color: "var(--text-primary)" }}>
            {audience === "plain"
              ? "Live 156-Stock S&P-500 Quantum Proof: Full-Chip 156Q, 12Q Compression & Real Error Cleanup"
              : "Live IBM Kingston (156Q) S&P-500 Frontier: CVaR-BF-DCQO vs QAOA, 12Q → 156-Asset PCE & ZNE/TREX Ladder"}
          </h3>
          <p style={{ margin: 0, fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            {data.marketProvenance}. All classical HiGHS/SA full-covariance bounds are reported alongside every live QPU run.
          </p>
        </div>

        <div
          role="tablist"
          aria-label="IBM Kingston live silicon suites"
          style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem" }}
        >
          {(
            [
              { id: "fullchip", label: "156Q & 100Q S&P-500", icon: Cpu },
              { id: "pce12q", label: "12Q PCE (13× Comp.)", icon: Layers },
              { id: "mitigation", label: "20Q/50Q Live ZNE", icon: ShieldCheck },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = subView === id;
            return (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setSubView(id)}
                style={{
                  minHeight: "44px",
                  padding: "0.45rem 0.85rem",
                  borderRadius: "8px",
                  border: active ? "1.5px solid #0f766e" : "1px solid var(--border-light)",
                  background: active ? "#f0fdfa" : "var(--bg-card)",
                  color: active ? "#0f766e" : "var(--text-primary)",
                  fontWeight: active ? 600 : 500,
                  fontSize: "0.82rem",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "0.4rem",
                  cursor: "pointer",
                }}
              >
                <Icon size={14} strokeWidth={1.75} aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {subView === "fullchip" && (
        <div className="pq-panel-enter">
          <div className="pq-hw-kpi-grid" style={{ marginBottom: "0.9rem" }}>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">Full-Chip 156Q Exact-K Enrichment</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                {s156.enrichmentVsRandom.toLocaleString()}×
              </div>
              <div className="pq-hw-kpi-sub">
                Raw exact K=50: 0.0% → {s156.exactKPct.toFixed(2)}% | 500 cz, d={s156.depthRange}, 0 SWAPs
              </div>
            </div>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">156Q Raw CVaR-10% Convergence</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                -{s156.cvarDropPct.toFixed(1)}%
              </div>
              <div className="pq-hw-kpi-sub">
                {s156.cvarRawStart.toFixed(2)} → {s156.cvarRawEnd.toFixed(2)} | Flips -{s156.flipsDropPct.toFixed(1)}% ({s156.flipsStart} → {s156.flipsEnd})
              </div>
            </div>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">100Q CVaR-BF-DCQO vs Live QAOA</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                {s100.cvarExactKPct.toFixed(2)}% vs {s100.qaoaExactKPct.toFixed(3)}%
              </div>
              <div className="pq-hw-kpi-sub">
                360× exact-K vs QAOA | Best {s100.cvarRepairedBest.toFixed(4)} (Sharpe {s100.cvarSharpe}) vs QAOA +{s100.qaoaRepairedBest.toFixed(3)}
              </div>
            </div>
            <div className="pq-hw-kpi">
              <div className="pq-hw-kpi-label">Honest Classical Full-Cov Bound</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                {s156.classicalExactFullCov.toFixed(3)} / {s100.classicalExactFullCov.toFixed(3)}
              </div>
              <div className="pq-hw-kpi-sub">
                HiGHS/SA (156A / 100A) still lead QPU ({s156.repairedBest.toFixed(3)} / {s100.cvarRepairedBest.toFixed(4)})
              </div>
            </div>
          </div>

          <div style={{ overflowX: "auto" }}>
            <table className="pq-hw-table" style={TABULAR}>
              <thead>
                <tr>
                  <th>Scale &amp; Live Method</th>
                  <th>Qubits / Native cz</th>
                  <th>Raw Exact-K Rate</th>
                  <th>Repaired Best Obj (Lower Better)</th>
                  <th>Job IDs (IBM Kingston)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>100Q Live QAOA p=1</strong></td>
                  <td>100Q / {s100.qaoaCz} cz (d={s100.qaoaDepth})</td>
                  <td>{s100.qaoaExactKPct.toFixed(3)}% (0.28× rand)</td>
                  <td>+{s100.qaoaRepairedBest.toFixed(4)} (mean {s100.qaoaRepairedMean.toFixed(3)})</td>
                  <td style={{ whiteSpace: "nowrap" }}><code translate="no">{s100.qaoaJobId}</code></td>
                </tr>
                <tr>
                  <td><strong>100Q Live CVaR-BF-DCQO (4 iters)</strong></td>
                  <td>100Q / {s100.cvarCz} cz (d={s100.cvarDepthRange})</td>
                  <td><strong>{s100.cvarExactKPct.toFixed(2)}% ({s100.cvarEnrichmentVsRandom}× rand)</strong></td>
                  <td><strong>{s100.cvarRepairedBest.toFixed(4)}</strong> (Sharpe {s100.cvarSharpe})</td>
                  <td style={{ whiteSpace: "nowrap" }}>
                    <code translate="no">{s100.cvarJobIds[0]}</code>
                    <span style={{ margin: "0 0.35rem", color: "var(--text-muted)" }}>→</span>
                    <code translate="no">{s100.cvarJobIds[3]}</code>
                  </td>
                </tr>
                <tr>
                  <td><strong>Full-Chip 156Q CVaR-BF-DCQO (4 iters)</strong></td>
                  <td>156Q / {s156.czCount} cz (d={s156.depthRange})</td>
                  <td><strong>{s156.exactKPct.toFixed(2)}% ({s156.enrichmentVsRandom.toLocaleString()}× rand)</strong></td>
                  <td><strong>{s156.repairedBest.toFixed(3)}</strong> (vs Random {s156.uniformRandomBest.toFixed(3)})</td>
                  <td style={{ whiteSpace: "nowrap" }}>
                    <code translate="no">{s156.jobIds[0]}</code>
                    <span style={{ margin: "0 0.35rem", color: "var(--text-muted)" }}>→</span>
                    <code translate="no">{s156.jobIds[3]}</code>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subView === "pce12q" && (
        <div className="pq-panel-enter">
          <div className="pq-hw-kpi-grid" style={{ marginBottom: "0.9rem" }}>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">Qubit Compression (All 156 Stocks)</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                12Q ({pce.compressionRatio.toFixed(1)}x)
              </div>
              <div className="pq-hw-kpi-sub">
                1 native hexagon plaquette · {pce.czCount} cz, d={pce.depth}, 0 SWAPs (3 bases: Z/X/Y)
              </div>
            </div>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">Live Hardware Correlator Fidelity</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                r = {pce.mitPearsonR.toFixed(4)}
              </div>
              <div className="pq-hw-kpi-sub">
                {pce.mitSignAgreePct.toFixed(2)}% sign agreement across all 156 2-body Pauli correlators
              </div>
            </div>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">12Q Mitigated Portfolio Objective</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                {pce.mitRepairedObj.toFixed(3)} ({pce.mitVsRandomPct.toFixed(1)}%)
              </div>
              <div className="pq-hw-kpi-sub">
                Sharpe {pce.mitSharpe.toFixed(2)} — within 3.7% of 156Q full-chip ({s156.repairedBest.toFixed(3)}) with 15x fewer cz!
              </div>
            </div>
            <div className="pq-hw-kpi">
              <div className="pq-hw-kpi-label">Hardware-Initialized 25-Swap Polish</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                {pce.polished25SwapObj.toFixed(4)}
              </div>
              <div className="pq-hw-kpi-sub">
                Matches exact classical HiGHS/SA full-cov bound ({s156.classicalExactFullCov.toFixed(4)})
              </div>
            </div>
          </div>

          <p style={{ margin: 0, fontSize: "0.83rem", color: "var(--text-secondary)" }}>
            <Activity size={14} strokeWidth={1.75} style={{ verticalAlign: "-2px", marginRight: "0.35rem" }} aria-hidden="true" />
            <strong>Job Provenance:</strong> Raw 12Q PCE <code>{pce.rawJobId}</code> (<code>r={pce.rawPearsonR.toFixed(4)}</code>, obj <code>{pce.rawRepairedObj.toFixed(3)}</code>) · XY4 DD + Twirling <code>{pce.mitJobId}</code> (<code>r={pce.mitPearsonR.toFixed(4)}</code>, obj <code>{pce.mitRepairedObj.toFixed(3)}</code>) · Plaquette qubits <code>[{pce.plaquetteLayout.join(",")}]</code>.
          </p>
        </div>
      )}

      {subView === "mitigation" && (
        <div className="pq-panel-enter">
          <div className="pq-hw-kpi-grid" style={{ marginBottom: "0.9rem" }}>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">Live 20Q ZNE [1,3,5] Error Cut</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                -47.6% Error
              </div>
              <div className="pq-hw-kpi-sub">
                |err| dropped 0.0261 → 0.0137 vs exact Statevector &lt;H&gt;={mit.exactIdeal20q.toFixed(4)}
              </div>
            </div>
            <div className="pq-hw-kpi">
              <div className="pq-hw-kpi-label">Honest L0 Twirling Finding</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                +38.7% Bias
              </div>
              <div className="pq-hw-kpi-sub">
                Twirling alone stochasticizes coherent errors before ZNE extrapolates them out
              </div>
            </div>
            <div className="pq-hw-kpi highlight">
              <div className="pq-hw-kpi-label">Live 50Q XY4 DD SamplerV2 Gain</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                +47% Exact-K
              </div>
              <div className="pq-hw-kpi-sub">
                1.98% → 2.91% exact-K | Raw CVaR-10% -18.3% (1.481 → 1.211) in 10.8s
              </div>
            </div>
            <div className="pq-hw-kpi">
              <div className="pq-hw-kpi-label">50Q DD + Twirling Tradeoff</div>
              <div className="pq-hw-kpi-value" style={TABULAR}>
                -1.522 Best
              </div>
              <div className="pq-hw-kpi-sub">
                22x wall time (242s) &amp; lower bulk exact-K (1.56%), yet best repaired tail sample
              </div>
            </div>
          </div>

          <div style={{ overflowX: "auto" }}>
            <table className="pq-hw-table" style={TABULAR}>
              <thead>
                <tr>
                  <th>20Q EstimatorV2 Live Arm (d={mit.depth20q}, {mit.cz20q} cz)</th>
                  <th>Measured &lt;H&gt; ± std</th>
                  <th>|&lt;H&gt; - &lt;H&gt;_ideal|</th>
                  <th>Error Change vs Raw</th>
                  <th>IBM Kingston Job ID</th>
                </tr>
              </thead>
              <tbody>
                {mit.arms20q.map((arm) => (
                  <tr key={arm.id}>
                    <td><strong>{arm.label}</strong></td>
                    <td>{arm.measured.toFixed(5)} ± {arm.stdErr.toFixed(5)}</td>
                    <td><strong>{arm.absErr.toFixed(5)}</strong></td>
                    <td>
                      {arm.id === "raw"
                        ? "baseline"
                        : `${arm.errorReductionPct > 0 ? "-" : "+"}${Math.abs(arm.errorReductionPct).toFixed(1)}%`}
                    </td>
                    <td><code>{arm.jobId}</code></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
