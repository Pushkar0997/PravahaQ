import { useEffect, useMemo, useState } from "react";
import { computeDeterministicPhysics } from "./data/livePhysicsEngine";
import {
  AlgorithmMode,
  AudienceMode,
  ScenarioPresetId,
  SimulationState,
} from "./types/engine";

interface PipelineStep {
  id: number;
  plainTitle: string;
  techTitle: string;
  plainDesc: string;
  techDesc: string;
  tag: string;
}

const PIPELINE_STEPS: PipelineStep[] = [
  {
    id: 0,
    plainTitle: "Map Tasks & Power Limits",
    techTitle: "HUBO to Ising Spin Glass",
    plainDesc:
      "Translates server heat caps, electricity prices, and job deadlines into one unified optimization problem.",
    techDesc:
      "Compiles mode-dependent linear capacities and optional cubic co-residency terms into an exact Ising Hamiltonian.",
    tag: "Formulation",
  },
  {
    id: 1,
    plainTitle: "Quantum-Inspired Search",
    techTitle: "BF-DCQO / PCE / MPS",
    plainDesc:
      "Explores thousands of server-and-power combinations in parallel instead of checking one greedy rule at a time.",
    techDesc:
      "Runs counterdiabatic bias-field impulses, sub-linear Pauli Correlation Encoding, or O(N chi^3) MPS chain sampling.",
    tag: "Search",
  },
  {
    id: 2,
    plainTitle: "Trim Work & Filter Noise",
    techTitle: "Paulihedral IR & Folded ZNE",
    plainDesc:
      "Removes redundant quantum operations automatically and estimates how results behave without hardware noise.",
    techDesc:
      "Applies statevector-preserving CX cancellation on QuantumCircuitIR plus unitary-folded ZNE and TREX inversion.",
    tag: "Compiler & QEM",
  },
  {
    id: 3,
    plainTitle: "Mathematical Safety Net",
    techTitle: "Constrained MILP Repair",
    plainDesc:
      "Double-checks every schedule before deployment. Fixes minor violations or honestly rejects impossible overloads.",
    techDesc:
      "Independent ScheduleValidator + scipy.optimize.milp minimum-Hamming projection; returns PROVEN_INFEASIBLE on overload.",
    tag: "Verification",
  },
];

const ALGORITHM_LABELS: Record<AlgorithmMode, { plain: string; tech: string }> = {
  bf_dcqo: {
    plain: "Counterdiabatic Quantum Search (Default)",
    tech: "BF-DCQO (Bias-Field Counterdiabatic)",
  },
  pce: {
    plain: "Compressed Qubit Search (Large Clusters)",
    tech: "Multistage PCE (Sub-Linear Qubits)",
  },
  mps: {
    plain: "Tensor-Network Simulator (No 2^N Blowup)",
    tech: "MPS Simulator (O(N chi^3) SVD Sampling)",
  },
  iqo_bnb: {
    plain: "Correlation Tree Search",
    tech: "IQO-BnB (Connected Covariance Rounding)",
  },
  cd_warm_qaoa: {
    plain: "Warm-Started Quantum Search",
    tech: "CD-WarmQAOA (Rotated-Z Mixer)",
  },
};

export function App() {
  const [audience, setAudience] = useState<AudienceMode>("plain");
  const [dataSource, setDataSource] = useState<"SANDBOX" | "LIVE_API">("SANDBOX");
  const [activeStep, setActiveStep] = useState<number>(0);
  const [preset, setPreset] = useState<ScenarioPresetId>("balanced");
  const [isOptimizing, setIsOptimizing] = useState<boolean>(false);
  const [drawerTab, setDrawerTab] = useState<"ir" | "heatmap" | "specs">("ir");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [livePayload, setLivePayload] = useState<Record<string, unknown> | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const [sim, setSim] = useState<SimulationState>({
    numNodes: 3,
    numTasks: 4,
    numPowerStates: 3,
    capacityScale: 1.0,
    algorithm: "bf_dcqo",
    sdk: "qiskit",
    topology: "heavy_hex",
    pceQubits: 5,
    unbalancedLambda1: 3.5,
    unbalancedLambda2: 6.0,
    cvarAlpha: 0.2,
    enableCubic3Body: false,
  });

  const physics = useMemo(() => computeDeterministicPhysics(sim), [sim]);

  const applyPreset = (id: ScenarioPresetId) => {
    setPreset(id);
    if (id === "balanced") {
      setSim((prev) => ({
        ...prev,
        numNodes: 3,
        numTasks: 4,
        numPowerStates: 3,
        capacityScale: 1.0,
      }));
    } else if (id === "peak") {
      setSim((prev) => ({
        ...prev,
        numNodes: 3,
        numTasks: 6,
        numPowerStates: 3,
        capacityScale: 0.85,
      }));
    } else {
      setSim((prev) => ({
        ...prev,
        numNodes: 2,
        numTasks: 5,
        numPowerStates: 2,
        capacityScale: 0.35,
      }));
    }
    triggerPulseAnimation();
  };

  const triggerPulseAnimation = () => {
    setIsOptimizing(true);
    let step = 0;
    setActiveStep(0);
    const interval = window.setInterval(() => {
      step += 1;
      if (step < PIPELINE_STEPS.length) {
        setActiveStep(step);
      } else {
        window.clearInterval(interval);
        setIsOptimizing(false);
      }
    }, 340);
  };

  useEffect(() => {
    if (dataSource !== "LIVE_API") {
      setApiError(null);
      return;
    }
    const baseUrl = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
    fetch(`${baseUrl}/api/v1/optimize/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        num_nodes: sim.numNodes,
        num_tasks: sim.numTasks,
        num_power_states: sim.numPowerStates,
        capacity_scale: sim.capacityScale,
        algorithm: sim.algorithm,
        sdk: sim.sdk,
        pce_qubits: sim.pceQubits,
        enable_cubic_3body: sim.enableCubic3Body,
      }),
    })
      .then(async (res) => {
        if (!res.ok) {
          const err = await res.json();
          throw new Error(err.detail || `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data) => {
        setLivePayload(data);
        setApiError(null);
      })
      .catch((err: Error) => {
        setApiError(err.message);
      });
  }, [dataSource, sim]);

  const handleCopy = (key: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1500);
  };

  const displayedCost =
    dataSource === "LIVE_API" && livePayload
      ? livePayload.operational_cost_f != null
        ? `$${Number(livePayload.operational_cost_f).toFixed(2)}`
        : "Rejected"
      : physics.operationalCostF != null
        ? `$${physics.operationalCostF.toFixed(2)}`
        : "Rejected";

  const maxBaselineCost = Math.max(...physics.baselines.map((b) => b.operationalCost), 1);

  // SVG Layout geometry for Interactive Cluster Diagram
  const svgWidth = 680;
  const svgHeight = Math.max(260, Math.max(physics.taskRouting.length, physics.nodes.length) * 56 + 44);
  const taskSpacing = (svgHeight - 60) / Math.max(physics.taskRouting.length, 1);
  const nodeSpacing = (svgHeight - 60) / Math.max(physics.nodes.length, 1);

  // Convergence SVG geometry
  const convMin = Math.min(...physics.bfIterations.map((p) => p.energy)) - 0.5;
  const convMax = Math.max(...physics.bfIterations.map((p) => p.energy)) + 0.5;
  const convPoints = physics.bfIterations
    .map((pt, idx) => {
      const x = 44 + (idx / Math.max(physics.bfIterations.length - 1, 1)) * 270;
      const y = 115 - ((pt.energy - convMin) / Math.max(convMax - convMin, 0.1)) * 90;
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <div>
      {/* Minimal Precision Topbar */}
      <nav className="pq-nav">
        <div className="pq-nav-inner">
          <a href="#top" className="pq-brand">
            <span className="pq-brand-mark" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
                <circle cx="12" cy="12" r="8" />
                <circle cx="12" cy="12" r="3" fill="currentColor" />
              </svg>
            </span>
            <span className="pq-brand-name">PravahaQ</span>
            <span className="pq-version-tag">v0.1.0</span>
          </a>

          <div className="pq-nav-controls">
            <div className="pq-segment" role="group" aria-label="Explanation depth">
              <button
                className={audience === "plain" ? "active" : ""}
                onClick={() => setAudience("plain")}
              >
                Plain English
              </button>
              <button
                className={audience === "technical" ? "active" : ""}
                onClick={() => setAudience("technical")}
              >
                Quantum & Math
              </button>
            </div>

            <button
              className="pq-status-pill"
              onClick={() =>
                setDataSource(dataSource === "SANDBOX" ? "LIVE_API" : "SANDBOX")
              }
              title="Toggle between interactive browser physics sandbox and local FastAPI backend"
            >
              <span className={`pq-dot ${dataSource === "LIVE_API" ? "live" : "sandbox"}`} />
              {dataSource === "LIVE_API" ? "Live FastAPI" : "Interactive Sandbox"}
            </button>

            <a
              href="https://github.com/Pushkar0997/PravahaQ"
              target="_blank"
              rel="noreferrer"
              className="pq-link-btn"
            >
              GitHub
            </a>
          </div>
        </div>
      </nav>

      <main id="top" className="pq-container">
        {dataSource === "LIVE_API" && apiError && (
          <div className="pq-api-banner error">
            <span>
              <strong>Backend unreachable ({apiError}).</strong> Start{" "}
              <code>uvicorn api.main:app --port 8000</code> locally or switch back to Interactive Sandbox.
            </span>
            <button className="pq-btn-secondary" onClick={() => setDataSource("SANDBOX")}>
              Use Sandbox
            </button>
          </div>
        )}

        {dataSource === "LIVE_API" && !apiError && livePayload && (
          <div className="pq-api-banner ok">
            <span>
              <strong>Connected to Live FastAPI Control Plane.</strong> Execution Mode:{" "}
              <code>{String(livePayload.execution_mode)}</code> · Memory Guard:{" "}
              <code>{String(livePayload.estimated_memory_mb)} MB</code>
            </span>
          </div>
        )}

        {/* Hero Section */}
        <section className="pq-hero">
          <div>
            <div className="pq-eyebrow">
              <span>Hybrid Quantum-Classical Optimization</span>
            </div>
            <h1>
              {audience === "plain"
                ? "Smarter AI server scheduling that never overheats a rack."
                : "Verified HUBO scheduling, canonical circuit IR, and MILP repair."}
            </h1>
            <p>
              {audience === "plain"
                ? "PravahaQ decides which server runs each AI job—and at what power level—to cut electricity costs while mathematically guaranteeing every thermal limit and deadline is respected."
                : "Coupled spatio-temporal task routing and power-mode allocation solved via BF-DCQO, sub-linear PCE, and O(N chi^3) MPS simulation, backed by algebraic CX cancellation and constrained MILP repair."}
            </p>
            <div className="pq-cta-row">
              <button className="pq-btn-primary" onClick={triggerPulseAnimation}>
                <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
                  <polygon points="5 3 19 12 5 21 5 3" />
                </svg>
                {isOptimizing ? "Running Pipeline..." : "Animate Optimization"}
              </button>
              <button
                className="pq-btn-secondary"
                onClick={() => applyPreset("overload")}
              >
                Test Overload Safety Net
              </button>
            </div>
          </div>

          <div className="pq-hero-metrics">
            <div className="pq-metric-box">
              <div className="pq-metric-label">
                {audience === "plain" ? "Schedule Cost" : "Operational Cost F(x)"}
              </div>
              <div className="pq-metric-val">{displayedCost}</div>
              <div className="pq-metric-sub">
                {physics.isFeasible
                  ? `${physics.costSavingsPct}% lower than naive rules`
                  : "Overload safely rejected"}
              </div>
            </div>

            <div className="pq-metric-box">
              <div className="pq-metric-label">
                {audience === "plain" ? "Safety Check" : "Independent Validator"}
              </div>
              <div
                className="pq-metric-val"
                style={{ color: physics.isFeasible ? "var(--emerald)" : "var(--rose)" }}
              >
                {physics.isFeasible ? "100% Safe" : "Overloaded"}
              </div>
              <div className="pq-metric-sub">
                {physics.isFeasible
                  ? `MILP repair flips: ${physics.hammingRepairDistance}`
                  : "PROVEN_INFEASIBLE"}
              </div>
            </div>

            <div className="pq-metric-box">
              <div className="pq-metric-label">
                {audience === "plain" ? "Operations Trimmed" : "Algebraic CX Saved"}
              </div>
              <div className="pq-metric-val">-{physics.paulihedralCxSavedPct}%</div>
              <div className="pq-metric-sub">
                {physics.paulihedralCxBefore} → {physics.paulihedralCxAfter} two-qubit gates
              </div>
            </div>

            <div className="pq-metric-box">
              <div className="pq-metric-label">
                {audience === "plain" ? "Quantum Footprint" : "Vars → Qubits"}
              </div>
              <div className="pq-metric-val">{physics.qubitsExecuted}Q</div>
              <div className="pq-metric-sub">
                Encoding {physics.totalBinaryVars} binary decisions
              </div>
            </div>
          </div>
        </section>

        {/* 4-Step Explainable Pipeline */}
        <section className="pq-section">
          <div className="pq-section-header">
            <div>
              <h2>How PravahaQ Works in 4 Steps</h2>
              <p>
                {audience === "plain"
                  ? "Click any stage to see how raw server demand turns into a verified, low-cost schedule."
                  : "End-to-end architecture from constrained HUBO compilation to exact MILP projection."}
              </p>
            </div>
          </div>

          <div className="pq-pipeline-grid">
            {PIPELINE_STEPS.map((step) => (
              <button
                key={step.id}
                className={`pq-step-card ${activeStep === step.id ? "active" : ""}`}
                onClick={() => setActiveStep(step.id)}
              >
                <div className="pq-step-num">
                  <span>STEP 0{step.id + 1}</span>
                  <span>{step.tag}</span>
                </div>
                <div className="pq-step-title">
                  {audience === "plain" ? step.plainTitle : step.techTitle}
                </div>
                <div className="pq-step-desc">
                  {audience === "plain" ? step.plainDesc : step.techDesc}
                </div>
              </button>
            ))}
          </div>
        </section>

        {/* Interactive Cluster Playground */}
        <section className="pq-section">
          <div className="pq-section-header">
            <div>
              <h2>Interactive Cluster & Power-Grid Playground</h2>
              <p>
                {audience === "plain"
                  ? "Pick a real-world scenario or drag the sliders to watch AI jobs route across servers in real time."
                  : "Adjust N nodes, M tasks, R power modes, and solver regime to inspect live capacity margins and routing."}
              </p>
            </div>
          </div>

          <div className="pq-playground">
            {/* Left Controls */}
            <aside className="pq-card">
              <div className="pq-metric-label" style={{ marginBottom: "0.6rem" }}>
                Quick Scenarios
              </div>
              <div className="pq-presets">
                <button
                  className={`pq-preset-btn ${preset === "balanced" ? "active" : ""}`}
                  onClick={() => applyPreset("balanced")}
                >
                  <span>Balanced Office Load</span>
                  <span style={{ fontSize: "0.72rem", opacity: 0.75 }}>3N · 4T</span>
                </button>
                <button
                  className={`pq-preset-btn ${preset === "peak" ? "active" : ""}`}
                  onClick={() => applyPreset("peak")}
                >
                  <span>Peak AI Traffic</span>
                  <span style={{ fontSize: "0.72rem", opacity: 0.75 }}>3N · 6T</span>
                </button>
                <button
                  className={`pq-preset-btn overload ${preset === "overload" ? "active" : ""}`}
                  onClick={() => applyPreset("overload")}
                >
                  <span>Thermal Overload Stress Test</span>
                  <span style={{ fontSize: "0.72rem", opacity: 0.75 }}>Infeasible</span>
                </button>
              </div>

              <div className="pq-control">
                <div className="pq-control-label">
                  <span>{audience === "plain" ? "Compute Servers" : "Edge Nodes (N)"}</span>
                  <strong>{sim.numNodes}</strong>
                </div>
                <input
                  type="range"
                  min={2}
                  max={4}
                  value={sim.numNodes}
                  onChange={(e) => setSim({ ...sim, numNodes: Number(e.target.value) })}
                />
              </div>

              <div className="pq-control">
                <div className="pq-control-label">
                  <span>{audience === "plain" ? "Incoming AI Jobs" : "Workload Tasks (M)"}</span>
                  <strong>{sim.numTasks}</strong>
                </div>
                <input
                  type="range"
                  min={2}
                  max={6}
                  value={sim.numTasks}
                  onChange={(e) => setSim({ ...sim, numTasks: Number(e.target.value) })}
                />
              </div>

              <div className="pq-control">
                <div className="pq-control-label">
                  <span>{audience === "plain" ? "Power Levels per Server" : "Operating Modes (R)"}</span>
                  <strong>{sim.numPowerStates}</strong>
                </div>
                <input
                  type="range"
                  min={1}
                  max={3}
                  value={sim.numPowerStates}
                  onChange={(e) => setSim({ ...sim, numPowerStates: Number(e.target.value) })}
                />
              </div>

              <div className="pq-control">
                <div className="pq-control-label">
                  <span>{audience === "plain" ? "Cooling / Power Headroom" : "Capacity Scale"}</span>
                  <strong>{Math.round(sim.capacityScale * 100)}%</strong>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={1.3}
                  step={0.05}
                  value={sim.capacityScale}
                  onChange={(e) => setSim({ ...sim, capacityScale: Number(e.target.value) })}
                />
              </div>

              <div className="pq-control" style={{ marginBottom: 0 }}>
                <div className="pq-control-label">
                  <span>{audience === "plain" ? "Optimization Engine" : "Quantum / Tensor Solver"}</span>
                </div>
                <select
                  className="pq-select"
                  value={sim.algorithm}
                  onChange={(e) =>
                    setSim({ ...sim, algorithm: e.target.value as AlgorithmMode })
                  }
                >
                  {(Object.keys(ALGORITHM_LABELS) as AlgorithmMode[]).map((key) => (
                    <option key={key} value={key}>
                      {audience === "plain"
                        ? ALGORITHM_LABELS[key].plain
                        : ALGORITHM_LABELS[key].tech}
                    </option>
                  ))}
                </select>
              </div>
            </aside>

            {/* Right Animated SVG Cluster Diagram */}
            <div className="pq-card">
              <div className="pq-canvas-header">
                <div>
                  <strong style={{ fontSize: "0.95rem" }}>
                    {audience === "plain"
                      ? "Live Task-to-Server Routing Map"
                      : "Coupled Assignment & Mode-Capacity Envelope"}
                  </strong>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                    {physics.isFeasible
                      ? "Every incoming job fits safely inside its assigned server's thermal envelope."
                      : "Total heat demand exceeds maximum hardware capacity — safety net refuses invalid deployment."}
                  </div>
                </div>
                <span className={`pq-verdict-badge ${physics.isFeasible ? "valid" : "invalid"}`}>
                  {physics.isFeasible
                    ? audience === "plain"
                      ? "Verified Safe Schedule"
                      : `VALID · ${physics.solverStatus}`
                    : audience === "plain"
                      ? "Overload Rejected Safely"
                      : "INVALID · PROVEN_INFEASIBLE"}
                </span>
              </div>

              <svg
                className="pq-cluster-svg"
                viewBox={`0 0 ${svgWidth} ${svgHeight}`}
                role="img"
                aria-label="Animated task routing diagram connecting AI jobs to compute servers"
              >
                {/* Column labels */}
                <text x="24" y="24" fontSize="11" fontWeight="700" fill="#64748b">
                  INCOMING AI JOBS
                </text>
                <text x="466" y="24" fontSize="11" fontWeight="700" fill="#64748b">
                  EDGE COMPUTE RACKS
                </text>

                {/* Animated Routing Curves */}
                {physics.taskRouting.map((r, idx) => {
                  const startX = 204;
                  const startY = 48 + idx * taskSpacing + 18;
                  const endX = 460;
                  const endY = 48 + r.nodeIndex * nodeSpacing + 22;
                  const ctrlX = (startX + endX) / 2;
                  const strokeColor = r.valid ? "#4f46e5" : "#e11d48";
                  return (
                    <path
                      key={`arc-${r.id}`}
                      d={`M ${startX} ${startY} C ${ctrlX} ${startY}, ${ctrlX} ${endY}, ${endX} ${endY}`}
                      fill="none"
                      stroke={strokeColor}
                      strokeWidth="2.2"
                      strokeOpacity="0.72"
                      className={`pq-flow-path ${isOptimizing ? "optimizing" : ""}`}
                    />
                  );
                })}

                {/* Task Nodes */}
                {physics.taskRouting.map((r, idx) => {
                  const y = 48 + idx * taskSpacing;
                  return (
                    <g key={`task-${r.id}`} transform={`translate(22, ${y})`}>
                      <rect
                        width="182"
                        height="38"
                        rx="9"
                        fill="#ffffff"
                        stroke={r.valid ? "#cbd5e1" : "#fda4af"}
                        strokeWidth="1.2"
                      />
                      <text x="12" y="16" fontSize="11.5" fontWeight="600" fill="#0f172a">
                        {r.task}
                      </text>
                      <text x="12" y="30" fontSize="10" fill="#64748b">
                        {r.watts}W · {r.latencyMs}ms
                      </text>
                      <circle cx="182" cy="19" r="4" fill={r.valid ? "#4f46e5" : "#e11d48"} />
                    </g>
                  );
                })}

                {/* Server Racks */}
                {physics.nodes.map((node, idx) => {
                  const y = 48 + idx * nodeSpacing;
                  const barW = Math.min(100, node.utilizationPct) * 1.66;
                  const barColor = node.overloaded
                    ? "#e11d48"
                    : node.utilizationPct > 85
                      ? "#d97706"
                      : "#059669";
                  return (
                    <g key={`node-${node.id}`} transform={`translate(462, ${y})`}>
                      <rect
                        width="196"
                        height="44"
                        rx="10"
                        fill={node.overloaded ? "#fff1f2" : "#ffffff"}
                        stroke={node.overloaded ? "#e11d48" : "#cbd5e1"}
                        strokeWidth="1.4"
                      />
                      <circle cx="0" cy="22" r="4" fill={node.overloaded ? "#e11d48" : "#059669"} />
                      <text x="14" y="17" fontSize="11.5" fontWeight="700" fill="#0f172a">
                        {node.name}
                      </text>
                      <text x="184" y="17" fontSize="10" fontWeight="600" fill="#4f46e5" textAnchor="end">
                        {node.modeName}
                      </text>
                      <rect x="14" y="25" width="166" height="6" rx="3" fill="#e2e8f0" />
                      <rect x="14" y="25" width={barW} height="6" rx="3" fill={barColor} />
                      <text x="14" y="40" fontSize="9.5" fill="#64748b">
                        {node.loadWatts}W / {node.capacityWatts}W ({node.utilizationPct}%)
                      </text>
                    </g>
                  );
                })}
              </svg>

              {/* Compact Rack Telemetry Strip */}
              <div className="pq-node-strip">
                {physics.nodes.map((node) => {
                  const fillColor = node.overloaded
                    ? "var(--rose)"
                    : node.utilizationPct > 85
                      ? "var(--amber)"
                      : "var(--emerald)";
                  return (
                    <div
                      key={node.id}
                      className={`pq-node-tile ${node.overloaded ? "overloaded" : ""}`}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.8rem", fontWeight: 700 }}>
                        <span>{node.name}</span>
                        <span style={{ color: "var(--accent)" }}>{node.modeName}</span>
                      </div>
                      <div className="pq-bar-track">
                        <div
                          className="pq-bar-fill"
                          style={{
                            width: `${Math.min(100, node.utilizationPct)}%`,
                            background: fillColor,
                          }}
                        />
                      </div>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem", color: "var(--text-muted)" }}>
                        <span>
                          {node.loadWatts}W / {node.capacityWatts}W
                        </span>
                        <span>${node.tariffPerKwh}/kWh</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        {/* Visual Comparison & Convergence Insights */}
        <section className="pq-section">
          <div className="pq-insights-grid">
            {/* Baseline Cost Comparison */}
            <div className="pq-card">
              <div style={{ marginBottom: "1rem" }}>
                <h3 style={{ fontFamily: "var(--font-display)", fontSize: "1.05rem" }}>
                  {audience === "plain"
                    ? "Why Joint Optimization Beats Simple Rules"
                    : "Head-to-Head Ablation: Operational Cost F(x)"}
                </h3>
                <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                  {audience === "plain"
                    ? "Lower bars mean cheaper electricity and faster response times under the exact same safety net."
                    : "All heuristics pass through the same scipy.optimize.milp repair layer to isolate solver quality."}
                </p>
              </div>

              {physics.baselines.map((row) => {
                const widthPct = Math.max(18, (row.operationalCost / maxBaselineCost) * 100);
                return (
                  <div key={row.method} className="pq-bar-row">
                    <div className="pq-bar-row-head">
                      <span style={{ fontWeight: row.highlight ? 700 : 500 }}>
                        {audience === "plain" ? row.plainLabel : row.method}
                      </span>
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                        ${row.operationalCost.toFixed(2)}{" "}
                        {row.costDeltaPct > 0 ? `(+${row.costDeltaPct}%)` : "(Optimal)"}
                      </span>
                    </div>
                    <div className="pq-compare-track">
                      <div
                        className="pq-compare-fill"
                        style={{
                          width: `${widthPct}%`,
                          background: row.highlight
                            ? "var(--accent)"
                            : row.costDeltaPct === 0
                              ? "var(--emerald)"
                              : "#cbd5e1",
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Convergence & ZNE Visual Card */}
            <div className="pq-card">
              <div style={{ marginBottom: "0.85rem" }}>
                <h3 style={{ fontFamily: "var(--font-display)", fontSize: "1.05rem" }}>
                  {audience === "plain"
                    ? "How the Search Improves Each Step"
                    : "BF-DCQO Convergence & Folded ZNE"}
                </h3>
                <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                  {audience === "plain"
                    ? "Each impulse tightens the solution toward lower energy while noise extrapolation removes hardware bias."
                    : `Surrogate <H_C> drops across 4 counterdiabatic impulses; ZNE c=0 estimate: ${physics.zneExtrapolated} ± ${physics.zneStdError}.`}
                </p>
              </div>

              <svg viewBox="0 0 340 140" style={{ width: "100%", height: "auto" }}>
                <line x1="40" y1="118" x2="320" y2="118" stroke="#e2e8f0" strokeWidth="1" />
                <line x1="40" y1="20" x2="40" y2="118" stroke="#e2e8f0" strokeWidth="1" />
                <polyline
                  fill="none"
                  stroke="#4f46e5"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={convPoints}
                />
                {physics.bfIterations.map((pt, idx) => {
                  const x = 44 + (idx / Math.max(physics.bfIterations.length - 1, 1)) * 270;
                  const y = 115 - ((pt.energy - convMin) / Math.max(convMax - convMin, 0.1)) * 90;
                  return (
                    <g key={pt.iter}>
                      <circle cx={x} cy={y} r="4.5" fill="#ffffff" stroke="#4f46e5" strokeWidth="2.5" />
                      <text x={x} y="133" fontSize="10" textAnchor="middle" fill="#64748b">
                        Step {pt.iter}
                      </text>
                    </g>
                  );
                })}
                <text x="44" y="14" fontSize="9.5" fontWeight="600" fill="#64748b">
                  LOWER ENERGY = BETTER SCHEDULE
                </text>
              </svg>

              <div
                style={{
                  marginTop: "0.75rem",
                  padding: "0.65rem 0.85rem",
                  borderRadius: "8px",
                  background: "var(--bg-page)",
                  border: "1px solid var(--border-light)",
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: "0.78rem",
                }}
              >
                <span style={{ color: "var(--text-secondary)" }}>
                  {audience === "plain" ? "Noise-Cleaned Estimate (ZNE)" : "Richardson ZNE (c=1,3,5 -> 0)"}
                </span>
                <strong style={{ fontFamily: "var(--font-mono)" }}>
                  {physics.zneExtrapolated} ± {physics.zneStdError}
                </strong>
              </div>
            </div>
          </div>
        </section>

        {/* Under the Hood — Engineering Inspector */}
        <section className="pq-section">
          <div className="pq-card">
            <div className="pq-section-header" style={{ marginBottom: "0.75rem" }}>
              <div>
                <h2>Under the Hood (For Engineers & Researchers)</h2>
                <p>Inspect the canonical quantum circuit exports, Ising interaction heatmap, and verification guarantees.</p>
              </div>
            </div>

            <div className="pq-drawer-tabs">
              <button
                className={`pq-drawer-tab ${drawerTab === "ir" ? "active" : ""}`}
                onClick={() => setDrawerTab("ir")}
              >
                OpenQASM 3.0 & CUDA-Q Export
              </button>
              <button
                className={`pq-drawer-tab ${drawerTab === "heatmap" ? "active" : ""}`}
                onClick={() => setDrawerTab("heatmap")}
              >
                Ising Interaction Heatmap
              </button>
              <button
                className={`pq-drawer-tab ${drawerTab === "specs" ? "active" : ""}`}
                onClick={() => setDrawerTab("specs")}
              >
                Verification & Architecture Specs
              </button>
            </div>

            {drawerTab === "ir" && (
              <div className="pq-code-grid">
                <div className="pq-code-panel">
                  <div className="pq-code-head">
                    <span>OpenQASM 3.0 · Canonical IR</span>
                    <button
                      className="pq-copy-btn"
                      onClick={() => handleCopy("qasm", physics.openqasm3)}
                    >
                      {copiedKey === "qasm" ? "Copied" : "Copy"}
                    </button>
                  </div>
                  <pre>{physics.openqasm3}</pre>
                </div>

                <div className="pq-code-panel">
                  <div className="pq-code-head">
                    <span>NVIDIA CUDA-Q Kernel</span>
                    <button
                      className="pq-copy-btn"
                      onClick={() => handleCopy("cudaq", physics.cudaqCode)}
                    >
                      {copiedKey === "cudaq" ? "Copied" : "Copy"}
                    </button>
                  </div>
                  <pre>{physics.cudaqCode}</pre>
                </div>
              </div>
            )}

            {drawerTab === "heatmap" && (
              <div className="pq-heatmap-wrap">
                <div
                  className="pq-heatmap"
                  style={{
                    gridTemplateColumns: `repeat(${physics.couplingMatrix.length}, 42px)`,
                  }}
                >
                  {physics.couplingMatrix.flatMap((row, rIdx) =>
                    row.map((val, cIdx) => {
                      const intensity = Math.min(1, Math.abs(val) / 2.2);
                      const bg =
                        val >= 0
                          ? `rgba(79, 70, 229, ${0.08 + intensity * 0.65})`
                          : `rgba(225, 29, 72, ${0.08 + intensity * 0.55})`;
                      const textColor = intensity > 0.55 ? "#ffffff" : "#0f172a";
                      return (
                        <div
                          key={`${rIdx}-${cIdx}`}
                          className="pq-heat-cell"
                          style={{ background: bg, color: textColor }}
                          title={`Qubit (${rIdx}, ${cIdx}): ${val}`}
                        >
                          {val.toFixed(1)}
                        </div>
                      );
                    })
                  )}
                </div>
                <div style={{ maxWidth: "38ch", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
                  <strong style={{ color: "var(--text-primary)", display: "block", marginBottom: "0.35rem" }}>
                    Reading the Coupling Matrix
                  </strong>
                  Diagonal entries represent single-qubit bias fields (local task/power cost), while off-diagonal
                  indigo cells represent pairwise penalty couplings enforcing one-hot task assignment and capacity limits.
                </div>
              </div>
            )}

            {drawerTab === "specs" && (
              <div className="pq-node-strip" style={{ marginTop: 0 }}>
                <div className="pq-node-tile">
                  <div className="pq-metric-label">Oracle Test Suite</div>
                  <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>33 / 33 Automated Checks</div>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                    Matrix-oracle verification for Pauli-Y indexing, AGP commutators, and rotated-Z mixers to 1e-13.
                  </div>
                </div>
                <div className="pq-node-tile">
                  <div className="pq-metric-label">Tensor Network</div>
                  <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>O(N chi^3) MPS Simulator</div>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                    Sequential chain-rule sampling and SVD truncation tracking with zero 2^N statevector allocation.
                  </div>
                </div>
                <div className="pq-node-tile">
                  <div className="pq-metric-label">Control Plane</div>
                  <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>Admission Guard + MILP</div>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                    Pre-execution qubit/RAM ceilings and independent feasibility validation before any schedule ships.
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>

        <footer className="pq-footer">
          <span>PravahaQ v0.1.0 · Hybrid Quantum-Classical Scheduling & Verification Framework</span>
          <span>
            <a
              href="https://github.com/Pushkar0997/PravahaQ"
              target="_blank"
              rel="noreferrer"
              style={{ color: "var(--accent)", textDecoration: "none", fontWeight: 600 }}
            >
              View Source & Research Paper on GitHub
            </a>
          </span>
        </footer>
      </main>
    </div>
  );
}
