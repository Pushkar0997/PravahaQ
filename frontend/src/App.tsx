import { KeyboardEvent, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  Copy,
  Cpu,
  ExternalLink,
  FlaskConical,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
  Zap,
} from "lucide-react";
import { Frontier156qSiliconCard } from "./components/Frontier156qSiliconCard";
import { IbmFezPostSelectionWidget } from "./components/IbmFezPostSelectionWidget";
import { Utility100qCard } from "./components/Utility100qCard";
import {
  PIPELINE_STAGE_DETAILS,
  PipelineStageInspector,
} from "./components/PipelineStageInspector";
import { computeDeterministicPhysics } from "./data/livePhysicsEngine";
import {
  VERIFIED_FRONTIER_156Q_SILICON,
  VERIFIED_HARDWARE_BENCHMARKS,
  VERIFIED_UTILITY_100Q_BENCHMARK,
} from "./data/verifiedHardwareBenchmarks";
import {
  AlgorithmMode,
  ApiConnectionState,
  AudienceMode,
  HardwareProofTab,
  HardwareTopology,
  QuickstartAlgorithm,
  QuickstartDomain,
  QuickstartSdk,
  ScenarioPresetId,
  SDKTarget,
  SimulationState,
  WorkspaceView,
} from "./types/engine";

const ALGORITHM_LABELS: Record<AlgorithmMode, { plain: string; tech: string }> = {
  bf_dcqo: {
    plain: "Counterdiabatic Quantum (Default)",
    tech: "BF-DCQO (Bias-Field Counterdiabatic)",
  },
  pce: {
    plain: "Compressed Qubit Search (Large Clusters)",
    tech: "Multistage PCE (Sub-Linear Qubits)",
  },
  mps: {
    plain: "Tensor-Network Simulator (No 2ᴺ Blowup)",
    tech: "MPS Simulator (O(N χ³) SVD Sampling)",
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

const VIEW_HASH_MAP: Record<WorkspaceView, string> = {
  overview: "#overview",
  playground: "#playground",
  hardware: "#hardware-proof",
  quickstart: "#quickstart",
};

const WORKSPACE_TABS: { id: WorkspaceView; label: string; shortLabel: string }[] = [
  { id: "overview", label: "Overview", shortLabel: "Overview" },
  { id: "playground", label: "Playground", shortLabel: "Playground" },
  { id: "hardware", label: "Hardware Proof", shortLabel: "Hardware" },
  { id: "quickstart", label: "Quickstart & CLI", shortLabel: "Quickstart" },
];

const HW_TAB_ORDER: HardwareProofTab[] = ["qpu", "gpu", "ablation", "zne"];

const QS_DOMAINS: { id: QuickstartDomain; label: string }[] = [
  { id: "edge_ai", label: "Edge-AI Microgrid" },
  { id: "portfolio", label: "Portfolio Optimization" },
  { id: "maxcut", label: "Weighted Max-Cut" },
  { id: "json", label: "Custom JSON HUBO" },
];

const QS_ALGORITHMS: { id: QuickstartAlgorithm; label: string }[] = [
  { id: "bf_dcqo", label: "BF-DCQO" },
  { id: "pce", label: "Multistage PCE" },
  { id: "iqo_bnb", label: "IQO-BnB" },
  { id: "mps", label: "MPS" },
];

const QS_SDKS: { id: QuickstartSdk; label: string }[] = [
  { id: "native", label: "Native" },
  { id: "qiskit", label: "Qiskit" },
  { id: "pennylane", label: "PennyLane" },
  { id: "cirq", label: "Cirq" },
];

function parseHashToView(hash: string): WorkspaceView {
  const normalized = hash.replace(/^#/, "").toLowerCase();
  if (normalized === "playground") return "playground";
  if (normalized === "hardware-proof" || normalized === "hardware") return "hardware";
  if (normalized === "quickstart" || normalized === "cli") return "quickstart";
  return "overview";
}

function buildQuickstartSnippets(
  domain: QuickstartDomain,
  algorithm: QuickstartAlgorithm,
  sdk: QuickstartSdk
): { cli: string; python: string } {
  const pceFlag = algorithm === "pce" ? " --qubits 4" : "";
  const pceKwarg = algorithm === "pce" ? ", num_qubits=4" : "";

  if (domain === "edge_ai") {
    return {
      cli: `pravaha-q optimize --domain edge_ai --nodes 2 --tasks 3 --power-states 1 --algorithm ${algorithm} --sdk ${sdk}${pceFlag}`,
      python: [
        "from pravaha_q import PravahaClient",
        "",
        `client = PravahaClient(default_sdk="${sdk}")`,
        "res = client.optimize_cluster(",
        `    num_nodes=2, num_tasks=3, algorithm="${algorithm}"${pceKwarg}`,
        ")",
        "print(res.best_bitstring, res.best_energy)",
      ].join("\n"),
    };
  }

  if (domain === "portfolio") {
    return {
      cli: `pravaha-q optimize --domain portfolio --assets 6 --budget 3 --algorithm ${algorithm} --sdk ${sdk}${pceFlag}`,
      python: [
        "from pravaha_q import PravahaClient",
        "from pravaha_q.domain.generic_hubo import (",
        "    generate_sample_portfolio,",
        ")",
        "",
        "mu, cov, k, triads = generate_sample_portfolio(",
        "    num_assets=6, budget_k=3, seed=42",
        ")",
        `client = PravahaClient(default_sdk="${sdk}")`,
        "out = client.optimize_portfolio(",
        "    mu, cov, budget_k=k, cubic_sector_triads=triads,",
        `    algorithm="${algorithm}"${pceKwarg},`,
        ")",
        "print(out.portfolio_metrics.selected_assets)",
      ].join("\n"),
    };
  }

  if (domain === "maxcut") {
    return {
      cli: `pravaha-q optimize --domain maxcut --nodes 6 --algorithm ${algorithm} --sdk ${sdk}${pceFlag}`,
      python: [
        "from pravaha_q import PravahaClient",
        "from pravaha_q.domain.generic_hubo import (",
        "    build_maxcut_hubo, generate_sample_maxcut,",
        ")",
        "",
        "edges = generate_sample_maxcut(num_nodes=6, seed=42)",
        "inst = build_maxcut_hubo(num_nodes=6, edges=edges)",
        `client = PravahaClient(default_sdk="${sdk}")`,
        `res = client.solve_hubo(inst.hubo, algorithm="${algorithm}"${pceKwarg})`,
        "print(res.best_bitstring, res.best_energy)",
      ].join("\n"),
    };
  }

  return {
    cli: `pravaha-q optimize --domain json --input-json my_hubo.json --algorithm ${algorithm} --sdk ${sdk}${pceFlag}`,
    python: [
      "from pravaha_q import PravahaClient",
      "from pravaha_q.domain.generic_hubo import load_hubo_from_json",
      "",
      'inst = load_hubo_from_json("my_hubo.json")',
      `client = PravahaClient(default_sdk="${sdk}")`,
      `res = client.solve_hubo(inst.hubo, algorithm="${algorithm}"${pceKwarg})`,
      "print(res.best_bitstring, res.best_energy)",
    ].join("\n"),
  };
}

export function App() {
  const [activeView, setActiveView] = useState<WorkspaceView>(() =>
    typeof window !== "undefined" ? parseHashToView(window.location.hash) : "overview"
  );
  const [audience, setAudience] = useState<AudienceMode>("plain");
  const [apiStatus, setApiStatus] = useState<ApiConnectionState>("disconnected");
  const [activeStep, setActiveStep] = useState<number>(0);
  const [preset, setPreset] = useState<ScenarioPresetId>("balanced");
  const [isOptimizing, setIsOptimizing] = useState<boolean>(false);
  const [showAdvancedPhysics, setShowAdvancedPhysics] = useState<boolean>(false);
  const [drawerTab, setDrawerTab] = useState<"ir" | "heatmap" | "specs">("ir");
  const [hwTab, setHwTab] = useState<HardwareProofTab>("qpu");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [qsDomain, setQsDomain] = useState<QuickstartDomain>("portfolio");
  const [qsAlgorithm, setQsAlgorithm] = useState<QuickstartAlgorithm>("bf_dcqo");
  const [qsSdk, setQsSdk] = useState<QuickstartSdk>("native");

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

  const navigateTo = (view: WorkspaceView, targetHwTab?: HardwareProofTab) => {
    setActiveView(view);
    if (targetHwTab) {
      setHwTab(targetHwTab);
    }

    if (typeof window !== "undefined") {
      const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      const nextHash = VIEW_HASH_MAP[view];
      if (window.location.hash !== nextHash) {
        window.history.replaceState(null, "", nextHash);
      }
      window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
    }
  };

  const handleWorkspaceTabKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const idx = WORKSPACE_TABS.findIndex((t) => t.id === activeView);
    if (e.key === "ArrowRight") {
      e.preventDefault();
      navigateTo(WORKSPACE_TABS[(idx + 1) % WORKSPACE_TABS.length].id);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      navigateTo(WORKSPACE_TABS[(idx - 1 + WORKSPACE_TABS.length) % WORKSPACE_TABS.length].id);
    } else if (e.key === "Home") {
      e.preventDefault();
      navigateTo(WORKSPACE_TABS[0].id);
    } else if (e.key === "End") {
      e.preventDefault();
      navigateTo(WORKSPACE_TABS[WORKSPACE_TABS.length - 1].id);
    }
  };

  const handleHwTabKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const idx = HW_TAB_ORDER.indexOf(hwTab);
    if (e.key === "ArrowRight") {
      e.preventDefault();
      setHwTab(HW_TAB_ORDER[(idx + 1) % HW_TAB_ORDER.length]);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setHwTab(HW_TAB_ORDER[(idx - 1 + HW_TAB_ORDER.length) % HW_TAB_ORDER.length]);
    } else if (e.key === "Home") {
      e.preventDefault();
      setHwTab(HW_TAB_ORDER[0]);
    } else if (e.key === "End") {
      e.preventDefault();
      setHwTab(HW_TAB_ORDER[HW_TAB_ORDER.length - 1]);
    }
  };

  useEffect(() => {
    const onHashChange = () => {
      setActiveView(parseHashToView(window.location.hash));
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const physics = useMemo(() => computeDeterministicPhysics(sim), [sim]);
  const quickstartSnippets = useMemo(
    () => buildQuickstartSnippets(qsDomain, qsAlgorithm, qsSdk),
    [qsDomain, qsAlgorithm, qsSdk]
  );

  const applyPreset = (id: ScenarioPresetId) => {
    setPreset(id);
    if (id === "balanced") {
      setSim((prev) => ({
        ...prev,
        numNodes: 3,
        numTasks: 4,
        numPowerStates: 3,
        capacityScale: 1.0,
        enableCubic3Body: false,
      }));
    } else if (id === "peak") {
      setSim((prev) => ({
        ...prev,
        numNodes: 3,
        numTasks: 6,
        numPowerStates: 3,
        capacityScale: 0.85,
        enableCubic3Body: false,
      }));
    } else if (id === "cubic_3body") {
      setSim((prev) => ({
        ...prev,
        numNodes: 3,
        numTasks: 5,
        numPowerStates: 3,
        capacityScale: 0.9,
        algorithm: "bf_dcqo",
        enableCubic3Body: true,
      }));
    } else {
      setSim((prev) => ({
        ...prev,
        numNodes: 2,
        numTasks: 5,
        numPowerStates: 2,
        capacityScale: 0.35,
        enableCubic3Body: false,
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
      if (step < PIPELINE_STAGE_DETAILS.length) {
        setActiveStep(step);
      } else {
        window.clearInterval(interval);
        setIsOptimizing(false);
      }
    }, 340);
  };

  const apiBaseUrl = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

  const handleToggleLocalApi = async () => {
    if (apiStatus === "connected") {
      setApiStatus("disconnected");
      setLivePayload(null);
      setApiError(null);
      return;
    }
    if (apiStatus === "connecting") {
      return;
    }

    setApiStatus("connecting");
    setApiError(null);
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 2500);

    try {
      const res = await fetch(`${apiBaseUrl}/api/v1/health`, {
        method: "GET",
        signal: controller.signal,
      });
      if (!res.ok) {
        throw new Error(`Health check returned HTTP ${res.status}`);
      }
      setApiStatus("connected");
      setApiError(null);
    } catch (err: unknown) {
      setLivePayload(null);
      setApiStatus("error");
      if (err instanceof DOMException && err.name === "AbortError") {
        setApiError("Timed out after 2.5s — localhost:8000 did not respond.");
      } else if (err instanceof TypeError) {
        setApiError("Connection refused — localhost:8000 is unreachable.");
      } else if (err instanceof Error) {
        setApiError(err.message);
      } else {
        setApiError("Unable to reach local FastAPI server on localhost:8000.");
      }
    } finally {
      window.clearTimeout(timeoutId);
    }
  };

  useEffect(() => {
    if (apiStatus !== "connected") {
      setLivePayload(null);
      return;
    }
    const controller = new AbortController();
    fetch(`${apiBaseUrl}/api/v1/optimize/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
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
          const err = await res.json().catch(() => ({}));
          throw new Error((err as { detail?: string }).detail || `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data) => {
        setLivePayload(data);
        setApiError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setLivePayload(null);
        setApiStatus("error");
        setApiError(
          err instanceof Error
            ? `Local FastAPI request failed (${err.message}).`
            : "Local FastAPI server disconnected."
        );
      });
    return () => controller.abort();
  }, [apiBaseUrl, apiStatus, sim]);

  const handleCopy = (key: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1500);
  };

  const displayedCost =
    apiStatus === "connected" && livePayload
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

  const ibm = VERIFIED_HARDWARE_BENCHMARKS.ibmQpu;
  const iqm = VERIFIED_HARDWARE_BENCHMARKS.iqmQpu;
  const fez = VERIFIED_HARDWARE_BENCHMARKS.ibmFez10q;
  const portfolioGpu = VERIFIED_HARDWARE_BENCHMARKS.portfolioHuboGpu;
  const portfolio24A = portfolioGpu.find((r) => r.numAssets === 24) ?? portfolioGpu[portfolioGpu.length - 1];
  const mpsN20 = VERIFIED_HARDWARE_BENCHMARKS.denseMpsN20Chi128;
  const multiseed = VERIFIED_HARDWARE_BENCHMARKS.multiseedT4Variance;
  const multiseedN22 = multiseed.rows.find((r) => r.numQubits === 22) ?? multiseed.rows[0];
  const multiseedN24 = multiseed.rows.find((r) => r.numQubits === 24) ?? multiseed.rows[multiseed.rows.length - 1];
  const zne001 = VERIFIED_HARDWARE_BENCHMARKS.zneSweep.find((r) => r.p2q === 0.001) ?? VERIFIED_HARDWARE_BENCHMARKS.zneSweep[1];
  const zne005 = VERIFIED_HARDWARE_BENCHMARKS.zneSweep.find((r) => r.p2q === 0.005) ?? VERIFIED_HARDWARE_BENCHMARKS.zneSweep[2];
  const zne035 = VERIFIED_HARDWARE_BENCHMARKS.zneSweep.find((r) => r.p2q === 0.035) ?? VERIFIED_HARDWARE_BENCHMARKS.zneSweep[VERIFIED_HARDWARE_BENCHMARKS.zneSweep.length - 1];
  const ibmMax = Math.max(...ibm.topBitstrings.map((b) => b.counts), 1);
  const iqmMax = Math.max(...iqm.topBitstrings.map((b) => b.counts), 1);

  return (
    <div>
      {/* Clean 4-Tab Precision Topbar (zero accidental localhost button) */}
      <nav className="pq-nav" aria-label="Primary navigation">
        <div className="pq-nav-inner">
          <a
            href="#overview"
            className="pq-brand"
            onClick={(e) => {
              e.preventDefault();
              navigateTo("overview");
            }}
          >
            <span className="pq-brand-mark" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
                <circle cx="12" cy="12" r="8" />
                <circle cx="12" cy="12" r="3" fill="currentColor" />
              </svg>
            </span>
            <span className="pq-brand-name">PravahaQ</span>
            <span className="pq-version-tag">v0.1.0</span>
          </a>

          <div
            className="pq-nav-tabs"
            role="tablist"
            aria-label="Workspace sections"
            onKeyDown={handleWorkspaceTabKeyDown}
          >
            {WORKSPACE_TABS.map((tab) => {
              const isActive = activeView === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  aria-current={isActive ? "page" : undefined}
                  className={`pq-nav-tab ${isActive ? "active" : ""}`}
                  onClick={() => navigateTo(tab.id)}
                >
                  <span className="pq-tab-full">{tab.label}</span>
                  <span className="pq-tab-short">{tab.shortLabel}</span>
                </button>
              );
            })}
          </div>

          <div className="pq-nav-controls">
            <div className="pq-segment" role="group" aria-label="Explanation depth">
              <button
                type="button"
                className={audience === "plain" ? "active" : ""}
                onClick={() => setAudience("plain")}
              >
                Plain English
              </button>
              <button
                type="button"
                className={audience === "technical" ? "active" : ""}
                onClick={() => setAudience("technical")}
              >
                Quantum & Math
              </button>
            </div>

            <a
              href="https://github.com/Pushkar0997/PravahaQ"
              target="_blank"
              rel="noreferrer"
              className="pq-link-btn"
              style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}
            >
              <span>GitHub</span>
              <ExternalLink size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
            </a>
          </div>
        </div>
      </nav>

      <main id="top" className="pq-container">
        {/* ================================================================
            VIEW 1: OVERVIEW (Default 10-second scannable landing screen)
            ================================================================ */}
        {activeView === "overview" && (
          <div role="tabpanel" aria-label="Overview">
            <section className="pq-hero">
              <div>
                <div className="pq-eyebrow">
                  <Cpu size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                  <span>Open-Source Quantum &amp; GPU Optimization Engine</span>
                </div>
                <h1>
                  {audience === "plain"
                    ? "Hybrid quantum & GPU search paired with a strict mathematical safety net."
                    : "Domain-agnostic 3-body HUBO, BF-DCQO, Multistage PCE, and cross-vendor QPU benchmarks."}
                </h1>
                <p>
                  {audience === "plain"
                    ? "PravahaQ uses GPUs and live quantum processors to generate high-quality scheduling and portfolio candidates, then verifies every hard limit with classical optimization—backed by live runs on IBM Heron r2, IQM Garnet, and Tesla T4 GPUs."
                    : "Compile arbitrary QUBO or 3-body HUBO problems (Edge-AI dispatch, Markowitz portfolios, Max-Cut, custom JSON) to canonical Paulihedral IR, sample on CuPy GPU or superconducting QPUs, and certify feasibility via deterministic HiGHS MILP projection."}
                </p>
                <div className="pq-cta-row">
                  <button
                    type="button"
                    className="pq-btn-primary"
                    onClick={() => navigateTo("hardware")}
                  >
                    <FlaskConical size={15} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                    <span>Explore Verified QPU Proof</span>
                  </button>
                  <button
                    type="button"
                    className="pq-btn-secondary"
                    onClick={() => navigateTo("playground")}
                  >
                    <SlidersHorizontal size={15} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                    <span>Try Interactive Playground</span>
                  </button>
                </div>
              </div>

              {/* 4 Verified Headline KPI Cards pulled verbatim from VERIFIED_HARDWARE_BENCHMARKS */}
              <div className="pq-hero-metrics" aria-label="Verified hardware headline metrics">
                <div className="pq-metric-box highlight">
                  <div className="pq-metric-label">
                    {audience === "plain" ? "Live Quantum Safety Gain" : "Live IBM 10Q + Cross-Vendor"}
                  </div>
                  <div className="pq-metric-val">
                    {fez.feasibilityEnrichmentVsRandom.toFixed(2)}× / -{fez.validatorPostSelection.costReductionPctVsBlind.toFixed(0)}%
                  </div>
                  <div className="pq-metric-sub">
                    {audience === "plain" ? (
                      <>
                        IBM 10-qubit runs find 4.15× more valid schedules and cut cost 37% via safety filtering; 6-qubit IBM &amp; IQM chips match exact optima.
                      </>
                    ) : (
                      <>
                        <code>{fez.backend}</code> 10Q hits exact <code>{fez.validatorPostSelection.bitstring}</code> (F={fez.validatorPostSelection.operationalCostF.toFixed(3)}); 6Q IBM+IQM both hit <code>{iqm.bestBitstring}</code>
                      </>
                    )}
                  </div>
                </div>

                <div className="pq-metric-box highlight">
                  <div className="pq-metric-label">
                    {audience === "plain" ? "GPU Search Speedup" : "3-Seed T4 Mean Speedup"}
                  </div>
                  <div className="pq-metric-val">
                    {multiseedN22.meanSpeedupVsCpu?.toFixed(2)}×
                  </div>
                  <div className="pq-metric-sub">
                    {audience === "plain"
                      ? `22-qubit simulation runs in ${(multiseedN22.meanElapsedMs / 1000).toFixed(2)}s on Tesla T4 (${multiseedN22.cvPct.toFixed(2)}% variance) vs. 34.6s on a 96-core Xeon CPU.`
                      : `N=22: ${(multiseedN22.meanElapsedMs / 1000).toFixed(2)} ± ${(multiseedN22.stdElapsedMs / 1000).toFixed(2)}s (${multiseedN22.cvPct.toFixed(2)}% CV); N=24: ${(multiseedN24.meanElapsedMs / 1000).toFixed(2)} ± ${(multiseedN24.stdElapsedMs / 1000).toFixed(2)}s`}
                  </div>
                </div>

                <div className="pq-metric-box">
                  <div className="pq-metric-label">
                    {audience === "plain" ? "Large-Scale GPU Capacity" : "3-Body HUBO & MPS GPU"}
                  </div>
                  <div className="pq-metric-val">
                    {portfolio24A.numAssets}A / 27Q
                  </div>
                  <div className="pq-metric-sub">
                    {audience === "plain"
                      ? `Solves a ${portfolio24A.numAssets}-stock portfolio in ${(portfolio24A.gpuC64Ms / 1000).toFixed(2)}s and 20-qubit dense tensor networks in ${(mpsN20.elapsedMs / 1000).toFixed(2)}s on one T4.`
                      : `${portfolio24A.numAssets}-asset Portfolio in ${(portfolio24A.gpuC64Ms / 1000).toFixed(2)}s; N=20 χ=128 MPS in ${(mpsN20.elapsedMs / 1000).toFixed(2)}s`}
                  </div>
                </div>

                <div className="pq-metric-box">
                  <div className="pq-metric-label">
                    {audience === "plain" ? "Hardware Error Cleanup" : "ZNE Bias Reduction"}
                  </div>
                  <div className="pq-metric-val">-{zne001.zneErrorReductionPct.toFixed(1)}%</div>
                  <div className="pq-metric-sub">
                    {audience === "plain"
                      ? `Noise extrapolation removes 73.1% of error at 0.1% gate noise—and honestly reports breakdown at 3.5% noise.`
                      : `At p_2Q=${zne001.p2q.toFixed(3)} (${zne001.rawFold1.toFixed(3)} → ${zne001.zneExtrapolated.toFixed(3)}); honest saturation at ${zne035.p2q.toFixed(3)}`}
                  </div>
                </div>
              </div>
            </section>

            {/* 3 "Choose Your Path" Cards — Ordered to Match Top Nav (Playground | Hardware Proof | Quickstart & CLI) */}
            <section className="pq-section">
              <div className="pq-section-header">
                <div>
                  <h2>Choose Your Path</h2>
                  <p>
                    {audience === "plain"
                      ? "Start with the browser simulator, review real quantum and GPU measurements, or run it on your own machine in 60 seconds."
                      : "Jump straight to the browser preview, empirical QPU/GPU JSON telemetry, or the 60-second CLI & SDK."}
                  </p>
                </div>
              </div>

              <div className="pq-path-grid">
                <article className="pq-path-card">
                  <div className="pq-path-head">
                    <div className="pq-path-tag">
                      {audience === "plain" ? "1 · Interactive Preview" : "1 · Interactive Exploration"}
                    </div>
                    <span className="pq-path-icon" aria-hidden="true">
                      <SlidersHorizontal size={15} strokeWidth={1.75} />
                    </span>
                  </div>
                  <h3>
                    {audience === "plain"
                      ? "Test 4 Live Constraint Scenarios"
                      : "Stress-Test 4 Live Scenarios"}
                  </h3>
                  <p>
                    {audience === "plain"
                      ? "Try balanced traffic, heavy AI spikes, multi-rack heat coupling, and an impossible overload that gets safely rejected in-browser."
                      : "Test balanced traffic, peak AI load, 3-body cubic thermal spikes, and PROVEN_INFEASIBLE overload rejection directly in-browser."}
                  </p>
                  <button
                    type="button"
                    className="pq-path-action"
                    onClick={() => navigateTo("playground")}
                  >
                    <span>Open Playground</span>
                    <ArrowRight size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                  </button>
                </article>

                <article className="pq-path-card">
                  <div className="pq-path-head">
                    <div className="pq-path-tag">
                      {audience === "plain" ? "2 · Real Hardware Data" : "2 · Researchers & Physicists"}
                    </div>
                    <span className="pq-path-icon" aria-hidden="true">
                      <FlaskConical size={15} strokeWidth={1.75} />
                    </span>
                  </div>
                  <h3>
                    {audience === "plain"
                      ? "Audit Live Quantum & GPU Results"
                      : "Inspect Verified QPU & GPU Proof"}
                  </h3>
                  <p>
                    {audience === "plain"
                      ? "Review real measurements from four IBM & IQM quantum processors (up to 156 qubits), Tesla T4 GPU scaling, and honest classical baselines."
                      : (
                        <>
                          Compare IBM Heron r2 (<code translate="no">ibm_kingston</code> 156Q, <code translate="no">{fez.backend}</code> 10Q, <code translate="no">{ibm.backend}</code> 6Q) vs. IQM Garnet, Tesla T4 scaling to N=27, and honest ZNE limits.
                        </>
                      )}
                  </p>
                  <button
                    type="button"
                    className="pq-path-action"
                    onClick={() => navigateTo("hardware")}
                  >
                    <span>Open Hardware Proof</span>
                    <ArrowRight size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                  </button>
                </article>

                <article className="pq-path-card">
                  <div className="pq-path-head">
                    <div className="pq-path-tag">
                      {audience === "plain" ? "3 · Run Locally" : "3 · Engineers & Builders"}
                    </div>
                    <span className="pq-path-icon" aria-hidden="true">
                      <Terminal size={15} strokeWidth={1.75} />
                    </span>
                  </div>
                  <h3>Run CLI &amp; Python SDK in 60s</h3>
                  <p>
                    {audience === "plain"
                      ? "Copy a 3-step install and command builder to run exact server scheduling, portfolio, or graph solvers locally in Python."
                      : "Generate copy-ready commands for Edge-AI, 3-body Portfolio, Max-Cut, or JSON HUBOs across Native, Qiskit, PennyLane, and Cirq."}
                  </p>
                  <button
                    type="button"
                    className="pq-path-action"
                    onClick={() => navigateTo("quickstart")}
                  >
                    <span>Open Quickstart &amp; CLI</span>
                    <ArrowRight size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                  </button>
                </article>
              </div>
            </section>

            {/* Concise 4-Step Pipeline */}
            <section className="pq-section">
              <div className="pq-section-header">
                <div>
                  <h2>How PravahaQ Works in 4 Steps</h2>
                  <p>
                    {audience === "plain"
                      ? "Click any stage to see how raw problem constraints turn into a verified, low-cost solution."
                      : "End-to-end architecture from constrained HUBO compilation to exact MILP projection."}
                  </p>
                </div>
              </div>

              <div className="pq-pipeline-grid">
                {PIPELINE_STAGE_DETAILS.map((step) => (
                  <button
                    key={step.id}
                    type="button"
                    aria-pressed={activeStep === step.id}
                    className={`pq-step-card ${activeStep === step.id ? "active" : ""}`}
                    onClick={() => setActiveStep(step.id)}
                  >
                    <div className="pq-step-num">
                      <span>Stage {step.id + 1}</span>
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

              <PipelineStageInspector
                activeStep={activeStep}
                audience={audience}
                onNavigate={navigateTo}
              />
            </section>
          </div>
        )}

        {/* ================================================================
            VIEW 2: PLAYGROUND (Simple by default + collapsible Advanced Physics)
            ================================================================ */}
        {activeView === "playground" && (
          <div role="tabpanel" aria-label="Interactive Playground">
            <div className="pq-sandbox-banner">
              <div className="pq-sandbox-banner-main">
                <span
                  className={`pq-dot ${apiStatus === "connected" && livePayload ? "live" : "sandbox"}`}
                  aria-hidden="true"
                />
                <span>
                  {apiStatus === "connected" && livePayload ? (
                    <>
                      <span className="pq-hw-pill gpu" style={{ marginRight: "0.45rem" }}>
                        Synced with Local FastAPI
                      </span>
                      <strong>Live Local Backend</strong> — executing exact Python/SciPy control plane on{" "}
                      <code>localhost:8000</code>.
                    </>
                  ) : (
                    <>
                      <span className="pq-hw-pill cpu" style={{ marginRight: "0.45rem" }}>
                        Browser Heuristic Preview
                      </span>
                      Run local CLI/Python for exact HUBO, Qiskit, GPU, or QPU execution.
                    </>
                  )}
                </span>
              </div>
              <div className="pq-sandbox-banner-actions">
                <button
                  type="button"
                  className="pq-btn-ghost pq-btn-sm"
                  onClick={() => navigateTo("quickstart")}
                >
                  <span>Open Quickstart &amp; CLI</span>
                  <ArrowRight size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="pq-btn-secondary pq-btn-sm"
                  onClick={triggerPulseAnimation}
                >
                  <Play size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                  <span>{isOptimizing ? "Animating Flow…" : "Animate Flow"}</span>
                </button>
              </div>
            </div>

            {/* Compact Live Sandbox KPI Strip */}
            <div className="pq-hw-kpi-grid" style={{ marginBottom: "1.25rem" }}>
              <div className="pq-hw-kpi">
                <div className="pq-hw-kpi-label">
                  {audience === "plain" ? "Schedule Cost" : "Operational Cost F(x)"}
                </div>
                <div className="pq-hw-kpi-value">{displayedCost}</div>
                <div className="pq-hw-kpi-sub">
                  {physics.isFeasible
                    ? `${physics.costSavingsPct}% lower than naive rules`
                    : "Overload safely rejected"}
                </div>
              </div>

              <div className="pq-hw-kpi">
                <div className="pq-hw-kpi-label">
                  {audience === "plain" ? "Safety Check" : "Independent Validator"}
                </div>
                <div
                  className="pq-hw-kpi-value"
                  style={{ color: physics.isFeasible ? "var(--emerald)" : "var(--rose)" }}
                >
                  {physics.isFeasible ? "100% Safe" : "Overloaded"}
                </div>
                <div className="pq-hw-kpi-sub">
                  {physics.isFeasible
                    ? `MILP repair flips: ${physics.hammingRepairDistance}`
                    : "PROVEN_INFEASIBLE"}
                </div>
              </div>

              <div className="pq-hw-kpi">
                <div className="pq-hw-kpi-label">
                  {audience === "plain" ? "Operations Trimmed" : "Algebraic CX Saved"}
                </div>
                <div className="pq-hw-kpi-value">-{physics.paulihedralCxSavedPct}%</div>
                <div className="pq-hw-kpi-sub">
                  {physics.paulihedralCxBefore} &rarr; {physics.paulihedralCxAfter} two-qubit gates
                </div>
              </div>

              <div className="pq-hw-kpi">
                <div className="pq-hw-kpi-label">
                  {audience === "plain" ? "Quantum Footprint" : "Vars → Qubits"}
                </div>
                <div className="pq-hw-kpi-value">{physics.qubitsExecuted}Q</div>
                <div className="pq-hw-kpi-sub">
                  Encoding {physics.totalBinaryVars} binary decisions
                </div>
              </div>
            </div>

            <section className="pq-section">
              <div className="pq-playground">
                {/* Left Controls — Simple by default, Advanced tucked behind disclosure */}
                <aside className="pq-card">
                  <div className="pq-metric-label" style={{ marginBottom: "0.6rem" }}>
                    One-Click Scenarios
                  </div>
                  <div className="pq-presets">
                    <button
                      type="button"
                      aria-pressed={preset === "balanced"}
                      className={`pq-preset-btn ${preset === "balanced" ? "active" : ""}`}
                      onClick={() => applyPreset("balanced")}
                    >
                      <span className="pq-preset-name">
                        <ShieldCheck size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                        Balanced Office Load
                      </span>
                      <span style={{ fontSize: "0.72rem", opacity: 0.75 }}>3N · 4T</span>
                    </button>
                    <button
                      type="button"
                      aria-pressed={preset === "peak"}
                      className={`pq-preset-btn ${preset === "peak" ? "active" : ""}`}
                      onClick={() => applyPreset("peak")}
                    >
                      <span className="pq-preset-name">
                        <Cpu size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                        Peak AI Traffic
                      </span>
                      <span style={{ fontSize: "0.72rem", opacity: 0.75 }}>3N · 6T</span>
                    </button>
                    <button
                      type="button"
                      aria-pressed={preset === "cubic_3body"}
                      className={`pq-preset-btn cubic ${preset === "cubic_3body" ? "active" : ""}`}
                      onClick={() => applyPreset("cubic_3body")}
                    >
                      <span className="pq-preset-name">
                        <Zap size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                        3-Body Cubic Spike
                      </span>
                      <span style={{ fontSize: "0.72rem", opacity: 0.75, whiteSpace: "nowrap" }}>3-Body</span>
                    </button>
                    <button
                      type="button"
                      aria-pressed={preset === "overload"}
                      className={`pq-preset-btn overload ${preset === "overload" ? "active" : ""}`}
                      onClick={() => applyPreset("overload")}
                    >
                      <span className="pq-preset-name">
                        <AlertTriangle size={14} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                        Thermal Overload Stress Test
                      </span>
                      <span style={{ fontSize: "0.72rem", opacity: 0.75 }}>Infeasible</span>
                    </button>
                  </div>

                  <div className="pq-control">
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

                  {/* Progressive Disclosure: Advanced Physics & Penalty Settings */}
                  <div className="pq-disclosure-wrap">
                    <button
                      type="button"
                      className="pq-disclosure-btn"
                      aria-expanded={showAdvancedPhysics}
                      onClick={() => setShowAdvancedPhysics((prev) => !prev)}
                    >
                      <span>Advanced Physics &amp; Penalty Settings</span>
                      <span className="pq-disclosure-chevron" aria-hidden="true">
                        {showAdvancedPhysics ? "−" : "+"}
                      </span>
                    </button>

                    {showAdvancedPhysics && (
                      <div className="pq-advanced-box">
                        <div className="pq-control">
                          <div className="pq-control-label">
                            <span>{audience === "plain" ? "Power Modes per Server" : "Operating Modes (R)"}</span>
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

                        <div className="pq-control">
                          <div className="pq-control-label">
                            <span>Execution SDK Target</span>
                          </div>
                          <select
                            className="pq-select"
                            value={sim.sdk}
                            onChange={(e) => setSim({ ...sim, sdk: e.target.value as SDKTarget })}
                          >
                            <option value="qiskit">Qiskit</option>
                            <option value="pennylane">PennyLane</option>
                            <option value="cirq">Cirq</option>
                            <option value="mps">MPS (Native)</option>
                          </select>
                        </div>

                        <div className="pq-control">
                          <div className="pq-control-label">
                            <span>Hardware Topology</span>
                          </div>
                          <select
                            className="pq-select"
                            value={sim.topology}
                            onChange={(e) =>
                              setSim({ ...sim, topology: e.target.value as HardwareTopology })
                            }
                          >
                            <option value="heavy_hex">Heavy-Hex (IBM Heron)</option>
                            <option value="planar_grid">Planar Grid (IQM / Sycamore)</option>
                            <option value="all_to_all">All-to-All (Trapped Ion)</option>
                          </select>
                        </div>

                        <div className="pq-control">
                          <div className="pq-control-label">
                            <span>PCE Physical Qubits</span>
                            <strong>{sim.pceQubits}Q</strong>
                          </div>
                          <input
                            type="range"
                            min={3}
                            max={8}
                            value={sim.pceQubits}
                            onChange={(e) => setSim({ ...sim, pceQubits: Number(e.target.value) })}
                          />
                        </div>

                        <div className="pq-control">
                          <div className="pq-control-label">
                            <span>Unbalanced Penalty &lambda;1 / &lambda;2</span>
                            <strong>
                              {sim.unbalancedLambda1.toFixed(1)} / {sim.unbalancedLambda2.toFixed(1)}
                            </strong>
                          </div>
                          <input
                            type="range"
                            min={1.0}
                            max={8.0}
                            step={0.5}
                            value={sim.unbalancedLambda1}
                            onChange={(e) =>
                              setSim({
                                ...sim,
                                unbalancedLambda1: Number(e.target.value),
                                unbalancedLambda2: Number((Number(e.target.value) * 1.7).toFixed(1)),
                              })
                            }
                          />
                        </div>

                        <div className="pq-control">
                          <div className="pq-control-label">
                            <span>CVaR Tail &alpha;</span>
                            <strong>{sim.cvarAlpha.toFixed(2)}</strong>
                          </div>
                          <input
                            type="range"
                            min={0.1}
                            max={0.5}
                            step={0.05}
                            value={sim.cvarAlpha}
                            onChange={(e) => setSim({ ...sim, cvarAlpha: Number(e.target.value) })}
                          />
                        </div>

                        <label className="pq-checkbox-row">
                          <input
                            type="checkbox"
                            checked={sim.enableCubic3Body}
                            onChange={(e) =>
                              setSim({ ...sim, enableCubic3Body: e.target.checked })
                            }
                          />
                          <span>Enable 3-body cubic co-residency HUBO term</span>
                        </label>
                      </div>
                    )}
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
                    <text x="24" y="24" fontSize="11" fontWeight="700" fill="#64748b">
                      INCOMING AI JOBS
                    </text>
                    <text x="466" y="24" fontSize="11" fontWeight="700" fill="#64748b">
                      EDGE COMPUTE RACKS
                    </text>

                    {physics.taskRouting.map((r, idx) => {
                      const startX = 204;
                      const startY = 48 + idx * taskSpacing + 18;
                      const endX = 460;
                      const endY = 48 + r.nodeIndex * nodeSpacing + 22;
                      const ctrlX = (startX + endX) / 2;
                      const strokeColor = r.valid ? "#0f766e" : "#e11d48";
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
                          <circle cx="182" cy="19" r="4" fill={r.valid ? "#0f766e" : "#e11d48"} />
                        </g>
                      );
                    })}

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
                          <text x="184" y="17" fontSize="10" fontWeight="600" fill="#0f766e" textAnchor="end">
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
                          key={`${preset}-${node.id}`}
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
                            {row.costDeltaPct > 0 ? `(+${row.costDeltaPct.toFixed(1)}%)` : "(Optimal)"}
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

                  <svg
                    viewBox="0 0 360 154"
                    style={{ width: "100%", height: "auto" }}
                    role="img"
                    aria-label="BF-DCQO surrogate energy convergence across 4 counterdiabatic steps"
                  >
                    {[0, 0.5, 1].map((frac) => {
                      const tickY = 122 - frac * 86;
                      const tickVal = convMin + frac * (convMax - convMin);
                      return (
                        <g key={frac}>
                          <line
                            x1="52"
                            y1={tickY}
                            x2="338"
                            y2={tickY}
                            stroke={frac === 0 ? "#cbd5e1" : "#e2e8f0"}
                            strokeWidth="1"
                            strokeDasharray={frac === 0 ? undefined : "3 3"}
                          />
                          <text
                            x="46"
                            y={tickY + 3.5}
                            fontSize="9.5"
                            fontFamily="var(--font-mono)"
                            textAnchor="end"
                            fill="#64748b"
                          >
                            {tickVal.toFixed(1)}
                          </text>
                        </g>
                      );
                    })}
                    <line x1="52" y1="26" x2="52" y2="122" stroke="#cbd5e1" strokeWidth="1" />
                    <polyline
                      fill="none"
                      stroke="#0f766e"
                      strokeWidth="2.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={physics.bfIterations
                        .map((pt, idx) => {
                          const x = 66 + (idx / Math.max(physics.bfIterations.length - 1, 1)) * 256;
                          const y = 122 - ((pt.energy - convMin) / Math.max(convMax - convMin, 0.1)) * 86;
                          return `${x},${y}`;
                        })
                        .join(" ")}
                    />
                    {physics.bfIterations.map((pt, idx) => {
                      const x = 66 + (idx / Math.max(physics.bfIterations.length - 1, 1)) * 256;
                      const y = 122 - ((pt.energy - convMin) / Math.max(convMax - convMin, 0.1)) * 86;
                      return (
                        <g key={pt.iter}>
                          <circle cx={x} cy={y} r="4.5" fill="#ffffff" stroke="#0f766e" strokeWidth="2.5" />
                          <text
                            x={x}
                            y={Math.max(24, y - 10)}
                            fontSize="9.5"
                            fontFamily="var(--font-mono)"
                            fontWeight="700"
                            textAnchor="middle"
                            fill="#0f172a"
                          >
                            {pt.energy.toFixed(2)}
                          </text>
                          <text x={x} y="140" fontSize="10" textAnchor="middle" fill="#64748b">
                            Step {pt.iter}
                          </text>
                        </g>
                      );
                    })}
                    <text x="52" y="15" fontSize="9.5" fontWeight="600" fill="#64748b">
                      {audience === "plain" ? "ENERGY SCORE (LOWER = BETTER)" : "SURROGATE <H_C> (LOWER = BETTER)"}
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
                      {audience === "plain" ? "Noise-Cleaned Estimate (ZNE)" : "Richardson ZNE (c=1,3,5 → 0)"}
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
                    <h2>Under the Hood (For Engineers &amp; Researchers)</h2>
                    <p>Inspect the canonical quantum circuit exports, Ising interaction heatmap, and verification guarantees.</p>
                  </div>
                </div>

                <div className="pq-drawer-tabs" role="tablist" aria-label="Technical inspection tabs">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={drawerTab === "ir"}
                    className={`pq-drawer-tab ${drawerTab === "ir" ? "active" : ""}`}
                    onClick={() => setDrawerTab("ir")}
                  >
                    OpenQASM 3.0 &amp; CUDA-Q Export
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={drawerTab === "heatmap"}
                    className={`pq-drawer-tab ${drawerTab === "heatmap" ? "active" : ""}`}
                    onClick={() => setDrawerTab("heatmap")}
                  >
                    Ising Interaction Heatmap
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={drawerTab === "specs"}
                    className={`pq-drawer-tab ${drawerTab === "specs" ? "active" : ""}`}
                    onClick={() => setDrawerTab("specs")}
                  >
                    Verification &amp; Architecture Specs
                  </button>
                </div>

                {drawerTab === "ir" && (
                  <div className="pq-code-grid">
                    <div className="pq-code-panel">
                      <div className="pq-code-head">
                        <span>OpenQASM 3.0 · Canonical IR</span>
                        <button
                          type="button"
                          className="pq-copy-btn"
                          onClick={() => handleCopy("qasm", physics.openqasm3)}
                        >
                          {copiedKey === "qasm" ? (
                            <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                          ) : (
                            <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                          )}
                          <span>{copiedKey === "qasm" ? "Copied" : "Copy"}</span>
                        </button>
                      </div>
                      <pre translate="no">{physics.openqasm3}</pre>
                    </div>

                    <div className="pq-code-panel">
                      <div className="pq-code-head">
                        <span>NVIDIA CUDA-Q Kernel</span>
                        <button
                          type="button"
                          className="pq-copy-btn"
                          onClick={() => handleCopy("cudaq", physics.cudaqCode)}
                        >
                          {copiedKey === "cudaq" ? (
                            <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                          ) : (
                            <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                          )}
                          <span>{copiedKey === "cudaq" ? "Copied" : "Copy"}</span>
                        </button>
                      </div>
                      <pre translate="no">{physics.cudaqCode}</pre>
                    </div>
                  </div>
                )}

                {drawerTab === "heatmap" && (
                  <div className="pq-heatmap-wrap">
                    <div className="pq-hw-table-wrap" style={{ width: "auto", maxWidth: "100%" }}>
                      <div
                        className="pq-heatmap"
                        style={{
                          gridTemplateColumns: `28px repeat(${physics.couplingMatrix.length}, 42px)`,
                        }}
                      >
                        <div className="pq-heatmap-axis-cell" style={{ width: "28px" }} aria-hidden="true" />
                        {physics.couplingMatrix.map((_, cIdx) => (
                          <div key={`col-${cIdx}`} className="pq-heatmap-axis-cell">
                            q{cIdx}
                          </div>
                        ))}
                        {physics.couplingMatrix.flatMap((row, rIdx) => [
                          <div key={`row-${rIdx}`} className="pq-heatmap-row-label">
                            q{rIdx}
                          </div>,
                          ...row.map((val, cIdx) => {
                            const cleanVal = Math.abs(val) < 0.05 ? 0 : val;
                            const intensity = Math.min(1, Math.abs(cleanVal) / 2.2);
                            const bg =
                              cleanVal >= 0
                                ? `rgba(15, 118, 110, ${0.07 + intensity * 0.72})`
                                : `rgba(225, 29, 72, ${0.07 + intensity * 0.65})`;
                            const textColor = intensity > 0.68 ? "#ffffff" : "#0f172a";
                            return (
                              <div
                                key={`${rIdx}-${cIdx}`}
                                className="pq-heat-cell"
                                style={{ background: bg, color: textColor }}
                                title={`Qubit (q${rIdx}, q${cIdx}): ${cleanVal.toFixed(2)}`}
                              >
                                {cleanVal.toFixed(1)}
                              </div>
                            );
                          }),
                        ])}
                      </div>
                    </div>
                    <div style={{ maxWidth: "38ch", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
                      <strong style={{ color: "var(--text-primary)", display: "block", marginBottom: "0.35rem" }}>
                        Reading the Coupling Matrix
                      </strong>
                      Diagonal entries (q<sub>i</sub>, q<sub>i</sub>) represent single-qubit bias fields (local task/power cost), while off-diagonal
                      teal cells represent pairwise penalty couplings enforcing one-hot task assignment and capacity limits.
                      <div className="pq-heatmap-legend" aria-label="Ising coupling color scale">
                        <div className="pq-heatmap-legend-bar" />
                        <div className="pq-heatmap-legend-ticks">
                          <span>-2.2 (Attractive)</span>
                          <span>0.0</span>
                          <span>+2.2 (Penalty)</span>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {drawerTab === "specs" && (
                  <div className="pq-node-strip" style={{ marginTop: 0 }}>
                    <div className="pq-node-tile">
                      <div className="pq-metric-label">Oracle Test Suite</div>
                      <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>110 Automated Checks</div>
                      <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                        Matrix-oracle verification for Pauli-Y indexing, AGP commutators, and rotated-Z mixers to 1e-13.
                      </div>
                    </div>
                    <div className="pq-node-tile">
                      <div className="pq-metric-label">Tensor Network</div>
                      <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>O(N χ³) MPS Simulator</div>
                      <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                        Sequential chain-rule sampling and SVD truncation tracking with zero 2<sup>N</sup> statevector allocation.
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
          </div>
        )}

        {/* ================================================================
            VIEW 3: HARDWARE PROOF (4 Verified Sub-Tabs — 100% Verbatim Data)
            ================================================================ */}
        {activeView === "hardware" && (
          <section id="hardware-proof" className="pq-section pq-hw-section" role="tabpanel" aria-label="Hardware Proof">
            <div className="pq-hw-card">
              <div className="pq-hw-header">
                <div>
                  <h2>
                    {audience === "plain"
                      ? "Verified Cross-Vendor QPU & GPU Benchmarks"
                      : "Verified Hardware Telemetry (IBM Heron r2, IQM Garnet & Tyrone Tesla T4)"}
                  </h2>
                  <p>
                    {audience === "plain"
                      ? "Recorded measurements from four live superconducting quantum processors (IBM ibm_kingston 156Q, ibm_fez 10Q, ibm_marrakesh 6Q, and IQM Resonance Garnet 6Q) plus our campus NVIDIA Tesla T4 GPU cluster—kept strictly separate from the interactive browser preview."
                      : "Verbatim empirical telemetry from committed JSON artifacts: IBM Heron r2 (ibm_kingston 156Q/100Q/50Q/20Q/12Q, ibm_fez 10Q, ibm_marrakesh 6Q), IQM Garnet (6Q), Tesla T4 CuPy BF-DCQO (N=8..27), 100Q/20Q MPS, 5-seed ablation, and live ZNE/TREX."}
                  </p>
                </div>
                <div className="pq-hw-badge-row">
                  <span className="pq-hw-badge">
                    Verified Artifacts · {VERIFIED_HARDWARE_BENCHMARKS.provenance.artifactDate} – 2026-12-22
                  </span>
                  <span className="pq-hw-badge pq-hw-badge-neutral">
                    Separate from Browser Preview
                  </span>
                </div>
              </div>

              <div className="pq-hw-provenance">
                <span>
                  <strong>IBM 10Q:</strong>{" "}
                  <code translate="no">{fez.backend}</code>{" "}
                  <button
                    type="button"
                    className={`pq-job-copy-btn ${copiedKey === "job-fez" ? "copied" : ""}`}
                    onClick={() => handleCopy("job-fez", fez.jobId)}
                    title="Copy IBM ibm_fez 10Q job ID"
                    translate="no"
                  >
                    <span>{fez.jobId}</span>
                    {copiedKey === "job-fez" ? (
                      <Check size={12} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                    ) : (
                      <Copy size={12} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                    )}
                  </button>
                </span>
                <span>
                  <strong>IBM 6Q:</strong>{" "}
                  <code translate="no">{ibm.backend}</code>{" "}
                  <button
                    type="button"
                    className={`pq-job-copy-btn ${copiedKey === "job-ibm" ? "copied" : ""}`}
                    onClick={() => handleCopy("job-ibm", ibm.jobId)}
                    title="Copy IBM ibm_marrakesh 6Q job ID"
                    translate="no"
                  >
                    <span>{ibm.jobId}</span>
                    {copiedKey === "job-ibm" ? (
                      <Check size={12} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                    ) : (
                      <Copy size={12} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                    )}
                  </button>
                </span>
                <span>
                  <strong>IQM 6Q:</strong>{" "}
                  <code translate="no">{iqm.backend}</code>{" "}
                  <button
                    type="button"
                    className={`pq-job-copy-btn ${copiedKey === "job-iqm" ? "copied" : ""}`}
                    onClick={() => handleCopy("job-iqm", iqm.jobId)}
                    title="Copy IQM Garnet 6Q job ID"
                    translate="no"
                  >
                    <span>{iqm.jobId.slice(0, 8)}…{iqm.jobId.slice(-4)}</span>
                    {copiedKey === "job-iqm" ? (
                      <Check size={12} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                    ) : (
                      <Copy size={12} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                    )}
                  </button>
                </span>
                <span>
                  <strong>GPU Node:</strong> {VERIFIED_HARDWARE_BENCHMARKS.provenance.tyroneHost} ·{" "}
                  NVIDIA Tesla T4, 15 GiB VRAM
                </span>
              </div>

              {/* 4 Verified Sub-Tabs */}
              <div
                className="pq-hw-tabs"
                role="tablist"
                aria-label="Verified hardware telemetry views"
                onKeyDown={handleHwTabKeyDown}
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={hwTab === "qpu"}
                  className={`pq-hw-tab ${hwTab === "qpu" ? "active" : ""}`}
                  onClick={() => setHwTab("qpu")}
                >
                  Cross-Vendor QPUs (IBM + IQM)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={hwTab === "gpu"}
                  className={`pq-hw-tab ${hwTab === "gpu" ? "active" : ""}`}
                  onClick={() => setHwTab("gpu")}
                >
                  Tesla T4 GPU (Up to 27Q)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={hwTab === "ablation"}
                  className={`pq-hw-tab ${hwTab === "ablation" ? "active" : ""}`}
                  onClick={() => setHwTab("ablation")}
                >
                  5-Seed Ablation
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={hwTab === "zne"}
                  className={`pq-hw-tab ${hwTab === "zne" ? "active" : ""}`}
                  onClick={() => setHwTab("zne")}
                >
                  ZNE Noise Limits
                </button>
              </div>

              {hwTab === "qpu" && (
                <div className="pq-panel-enter">
                  <Frontier156qSiliconCard
                    data={VERIFIED_FRONTIER_156Q_SILICON}
                    audience={audience}
                  />

                  <Utility100qCard
                    benchmark={VERIFIED_UTILITY_100Q_BENCHMARK}
                    audience={audience}
                  />

                  <IbmFezPostSelectionWidget fez={fez} audience={audience} />

                  <div className="pq-hw-kpi-grid">
                    <div className="pq-hw-kpi">
                      <div className="pq-hw-kpi-label">IBM Heron r2 ({ibm.backend})</div>
                      <div className="pq-hw-kpi-value">{ibm.optimalProbabilityPct.toFixed(2)}%</div>
                      <div className="pq-hw-kpi-sub">
                        {ibm.topology} · {ibm.shots} shots · d={ibm.transpiledDepth}, {ibm.transpiled2qGates} 2Q
                      </div>
                    </div>
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">IQM Resonance ({iqm.backend})</div>
                      <div className="pq-hw-kpi-value">
                        #1 Mode ({iqm.optimalProbabilityPct.toFixed(2)}%)
                      </div>
                      <div className="pq-hw-kpi-sub">
                        {iqm.topology} · {iqm.shots} shots · d={iqm.transpiledDepth}, {iqm.transpiled2qGates} 2Q
                      </div>
                    </div>
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">
                        {audience === "plain" ? "Identical Raw Optimum" : "Cross-Vendor Raw F(x)"}
                      </div>
                      <div className="pq-hw-kpi-value">{iqm.operationalCostF.toFixed(6)}</div>
                      <div className="pq-hw-kpi-sub">
                        State <code>{iqm.bestBitstring}</code> · Hamming repair: 0 on both QPUs
                      </div>
                    </div>
                    <div className="pq-hw-kpi">
                      <div className="pq-hw-kpi-label">Square vs Heavy-Hex</div>
                      <div className="pq-hw-kpi-value">-39.8% Depth</div>
                      <div className="pq-hw-kpi-sub">
                        Depth {ibm.transpiledDepth} &rarr; {iqm.transpiledDepth} · 2Q {ibm.transpiled2qGates} &rarr; {iqm.transpiled2qGates} (-15.7%)
                      </div>
                    </div>
                  </div>

                  {/* Side-by-Side Cross-Vendor Comparison Table */}
                  <div className="pq-hw-panel pq-hw-compare-panel">
                    <h3>
                      {audience === "plain"
                        ? "Side-by-Side Comparison: IBM Heron r2 vs. IQM Resonance Garnet"
                        : "Cross-Vendor Superconducting QPU Execution Matrix (2N-3T-1R, 6Q)"}
                    </h3>
                    <p className="pq-hw-panel-sub">
                      {audience === "plain"
                        ? "The exact same 6-qubit schedule ran on two independent quantum hardware architectures with zero simulator fallback (is_fallback = false)."
                        : "Compiled from identical 90-2Q-gate Paulihedral IR; both QPUs executed in ExecutionMode.HARDWARE with single-register measurement and big-endian decoding."}
                    </p>
                    <div className="pq-mobile-scroll-hint" aria-hidden="true">
                      Swipe table horizontally &rarr;
                    </div>
                    <div className="pq-hw-table-wrap">
                      <table className="pq-hw-table">
                        <thead>
                          <tr>
                            <th>Metric</th>
                            <th>
                              <span className="pq-hw-vendor-pill ibm">IBM · {ibm.backend}</span>
                            </th>
                            <th>
                              <span className="pq-hw-vendor-pill iqm">IQM · {iqm.backend}</span>
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr>
                            <td className="text-col">Architecture / Topology</td>
                            <td>
                              {ibm.processor} ({ibm.topology})
                            </td>
                            <td>
                              {iqm.processor} ({iqm.topology})
                            </td>
                          </tr>
                          <tr>
                            <td className="text-col">Live Hardware Job ID</td>
                            <td>{ibm.jobId}</td>
                            <td>{iqm.jobId}</td>
                          </tr>
                          <tr>
                            <td className="text-col">Shots / Wall-Clock Time</td>
                            <td>
                              {ibm.shots} shots · {(ibm.executionTimeMs / 1000).toFixed(2)}s
                            </td>
                            <td>
                              {iqm.shots} shots · {(iqm.executionTimeMs / 1000).toFixed(2)}s
                            </td>
                          </tr>
                          <tr>
                            <td className="text-col">Transpiled Depth / 2Q Gates</td>
                            <td>
                              depth {ibm.transpiledDepth} · {ibm.transpiled2qGates} 2Q (from {ibm.routed2qGates} routed)
                            </td>
                            <td>
                              depth {iqm.transpiledDepth} · {iqm.transpiled2qGates} 2Q (from {iqm.routed2qGates} routed)
                            </td>
                          </tr>
                          <tr className="pq-hw-row-highlight">
                            <td className="text-col">Optimal &quot;010101&quot; Raw Hit Rate</td>
                            <td>
                              {ibm.bestBitstringCounts}/{ibm.shots} ({ibm.optimalProbabilityPct.toFixed(2)}%, rank #{ibm.optimalRank})
                            </td>
                            <td>
                              <strong>
                                {iqm.bestBitstringCounts}/{iqm.shots} ({iqm.optimalProbabilityPct.toFixed(2)}%, #1 mode)
                              </strong>
                            </td>
                          </tr>
                          <tr>
                            <td className="text-col">Raw Cost F(x) &amp; Repair</td>
                            <td>
                              VALID · {ibm.operationalCostF.toFixed(6)} · Hamming={ibm.hammingRepairDistance}
                            </td>
                            <td>
                              VALID · {iqm.operationalCostF.toFixed(6)} · Hamming={iqm.hammingRepairDistance}
                            </td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Side-by-Side Top-10 Bitstring Distributions */}
                  <div className="pq-hw-two-col">
                    <div className="pq-hw-panel">
                      <h3>
                        {audience === "plain"
                          ? "IBM ibm_marrakesh — Top-10 Schedules (512 Shots)"
                          : "IBM Heron r2 (ibm_marrakesh) Top-10 Distribution"}
                      </h3>
                      <p className="pq-hw-panel-sub">
                        Teal bar marks raw valid optimal <code>{ibm.bestBitstring}</code> (
                        {ibm.bestBitstringCounts}/{ibm.shots} = {ibm.optimalProbabilityPct.toFixed(2)}%,
                        depth {ibm.transpiledDepth}, {ibm.transpiled2qGates} 2Q).
                      </p>
                      <div className="pq-hw-bar-list">
                        {ibm.topBitstrings.map((item) => (
                          <div key={`ibm-${item.bitstring}`} className="pq-hw-bar-row">
                            <span className="pq-hw-bar-label">
                              {item.bitstring}
                              {item.isRawOptimal ? " *" : ""}
                            </span>
                            <div className="pq-hw-bar-track">
                              <div
                                className={`pq-hw-bar-fill ${item.isRawOptimal ? "teal" : "navy"}`}
                                style={{ width: `${(item.counts / ibmMax) * 100}%` }}
                              />
                            </div>
                            <span className="pq-hw-bar-val">
                              {item.counts} ({item.probabilityPct.toFixed(1)}%)
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="pq-hw-panel">
                      <h3>
                        {audience === "plain"
                          ? "IQM Garnet — Top-10 Schedules (256 Shots)"
                          : "IQM Resonance (garnet) Top-10 Distribution"}
                      </h3>
                      <p className="pq-hw-panel-sub">
                        Square-lattice routing cuts depth to {iqm.transpiledDepth} ({iqm.transpiled2qGates} 2Q),
                        lifting raw optimal <code>{iqm.bestBitstring}</code> to #1 mode (
                        {iqm.bestBitstringCounts}/{iqm.shots} = {iqm.optimalProbabilityPct.toFixed(2)}%).
                      </p>
                      <div className="pq-hw-bar-list">
                        {iqm.topBitstrings.map((item) => (
                          <div key={`iqm-${item.bitstring}`} className="pq-hw-bar-row">
                            <span className="pq-hw-bar-label">
                              {item.bitstring}
                              {item.isRawOptimal ? " *" : ""}
                            </span>
                            <div className="pq-hw-bar-track">
                              <div
                                className={`pq-hw-bar-fill ${item.isRawOptimal ? "teal" : "amber"}`}
                                style={{ width: `${(item.counts / iqmMax) * 100}%` }}
                              />
                            </div>
                            <span className="pq-hw-bar-val">
                              {item.counts} ({item.probabilityPct.toFixed(1)}%)
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {hwTab === "gpu" && (
                <div className="pq-panel-enter">
                  <div className="pq-hw-kpi-grid">
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">3-Seed N=22 Speedup</div>
                      <div className="pq-hw-kpi-value">
                        {multiseedN22.meanSpeedupVsCpu?.toFixed(2)}×
                      </div>
                      <div className="pq-hw-kpi-sub">
                        {(multiseedN22.meanElapsedMs / 1000).toFixed(2)} ± {(multiseedN22.stdElapsedMs / 1000).toFixed(2)}s ({multiseedN22.cvPct.toFixed(2)}% CV) vs 34.57s Xeon
                      </div>
                    </div>
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">3-Body Portfolio HUBO</div>
                      <div className="pq-hw-kpi-value">
                        {portfolio24A.numAssets}A in {(portfolio24A.gpuC64Ms / 1000).toFixed(2)}s
                      </div>
                      <div className="pq-hw-kpi-sub">
                        {portfolio24A.dimLabel} amps · {(portfolio24A.poolTotalMb / 1024).toFixed(2)} GiB pool · 20A 13.99×
                      </div>
                    </div>
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">Dense-MPS N=20 Stretch</div>
                      <div className="pq-hw-kpi-value">
                        {(mpsN20.elapsedMs / 1000).toFixed(2)}s (chi={mpsN20.maxBondDim})
                      </div>
                      <div className="pq-hw-kpi-sub">
                        {(mpsN20.poolTotalMb / 1024).toFixed(2)} GiB pool · N=16 chi=128: 22.03× vs CPU
                      </div>
                    </div>
                    <div className="pq-hw-kpi">
                      <div className="pq-hw-kpi-label">Max Statevector Scale</div>
                      <div className="pq-hw-kpi-value">N = 27 (134.22M)</div>
                      <div className="pq-hw-kpi-sub">
                        63.23s on single Tesla T4 · 8.50 GiB VRAM pool
                      </div>
                    </div>
                  </div>

                  <div className="pq-hw-two-col">
                    <div className="pq-hw-panel">
                      <h3>
                        {audience === "plain"
                          ? "Statevector Scaling on Tesla T4 (8 to 27 Qubits)"
                          : "BF-DCQO Scaling: Xeon CPU vs Tesla T4 (N=8..27)"}
                      </h3>
                      <p className="pq-hw-panel-sub">
                        {audience === "plain"
                          ? "GPU overtakes CPU at 16 qubits (2.09×), reaches 21.33× at 22 qubits, and scales to 134.22 million amplitudes at 27 qubits on a single 15 GiB Tesla T4."
                          : "On-device xp diagonal cuts N=22 c64 runtime to 1.62s (21.33× vs 34.57s CPU), enabling N=24 (6.46s), N=26 (29.76s), and N=27 (63.23s, 8.50 GiB pool) within 15 GiB VRAM."}
                      </p>
                      <div className="pq-mobile-scroll-hint" aria-hidden="true">
                        Swipe table horizontally &rarr;
                      </div>
                      <div className="pq-hw-table-wrap">
                        <table className="pq-hw-table">
                          <thead>
                            <tr>
                              <th>N</th>
                              <th>States</th>
                              <th>CPU c128</th>
                              <th>T4 c64</th>
                              <th>Speedup</th>
                              <th>VRAM</th>
                            </tr>
                          </thead>
                          <tbody>
                            {VERIFIED_HARDWARE_BENCHMARKS.bfDcqoScaling.map((row) => (
                              <tr
                                key={row.numQubits}
                                className={
                                  row.numQubits === 22 || row.numQubits === 27
                                    ? "pq-hw-row-highlight"
                                    : ""
                                }
                              >
                                <td>{row.numQubits}Q</td>
                                <td>{row.dimLabel}</td>
                                <td>
                                  {row.cpuC128Ms != null
                                    ? row.cpuC128Ms >= 1000
                                      ? `${(row.cpuC128Ms / 1000).toFixed(2)}s`
                                      : `${row.cpuC128Ms.toFixed(1)}ms`
                                    : "--"}
                                </td>
                                <td>
                                  {row.gpuC64Ms >= 1000
                                    ? `${(row.gpuC64Ms / 1000).toFixed(2)}s`
                                    : `${row.gpuC64Ms.toFixed(1)}ms`}
                                </td>
                                <td>
                                  {row.speedupC64VsCpu != null ? (
                                    <span
                                      className={`pq-hw-pill ${
                                        row.speedupC64VsCpu >= 1.0 ? "gpu" : "cpu"
                                      }`}
                                    >
                                      {row.speedupC64VsCpu.toFixed(2)}×
                                    </span>
                                  ) : (
                                    <span className="pq-hw-pill gpu">GPU-only</span>
                                  )}
                                </td>
                                <td>
                                  {row.vramMiB >= 1024
                                    ? `${(row.vramMiB / 1024).toFixed(2)} GiB`
                                    : `${row.vramMiB.toFixed(1)} MiB`}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="pq-hw-panel">
                      <h3>
                        {audience === "plain"
                          ? "Dense Tensor-Network Crossover (16 Qubits, up to chi=192)"
                          : "Dense-MPS SVD Crossover (N=16, chi=16..192)"}
                      </h3>
                      <p className="pq-hw-panel-sub">
                        {audience === "plain"
                          ? "Validates why PravahaQ automatically keeps small bond dimensions on CPU and dispatches chi >= 64 to GPU (22.03× faster at chi = 128, scaling to chi = 192 in 31.91s)."
                          : "Empirically validates MPSSimulator backend='auto' crossover: cuSOLVER launch latency dominates at chi <= 32, flipping to 5.59× (chi=64), 22.03× (chi=128), and chi=192 stretch (31.91s, trunc_err=0.4103)."}
                      </p>
                      <div className="pq-hw-bar-list" style={{ marginBottom: "1rem" }}>
                        {VERIFIED_HARDWARE_BENCHMARKS.denseMpsCrossover.map((pt) => {
                          const logMax = Math.log10(350000);
                          const cpuPct =
                            pt.cpuC128Ms != null
                              ? Math.max(8, (Math.log10(pt.cpuC128Ms) / logMax) * 100)
                              : 0;
                          const gpuPct = Math.max(8, (Math.log10(pt.gpuC64Ms) / logMax) * 100);
                          return (
                            <div key={pt.chi} style={{ marginBottom: "0.45rem" }}>
                              <div
                                style={{
                                  display: "flex",
                                  justifyContent: "space-between",
                                  fontSize: "0.76rem",
                                  marginBottom: "0.22rem",
                                }}
                              >
                                <strong style={{ fontFamily: "var(--font-mono)" }}>
                                  chi = {pt.chi}
                                </strong>
                                <span>
                                  <span
                                    className={`pq-hw-pill ${
                                      pt.autoRouteTarget === "GPU" ? "gpu" : "cpu"
                                    }`}
                                  >
                                    {pt.speedupGpuVsCpu != null
                                      ? `${pt.speedupGpuVsCpu.toFixed(2)}× · auto → ${pt.autoRouteTarget}`
                                      : `GPU stretch · err=${pt.truncationError.toFixed(4)}`}
                                  </span>
                                </span>
                              </div>
                              {pt.cpuC128Ms != null && (
                                <div className="pq-hw-bar-row">
                                  <span className="pq-hw-bar-label">CPU c128</span>
                                  <div className="pq-hw-bar-track">
                                    <div
                                      className="pq-hw-bar-fill navy"
                                      style={{ width: `${cpuPct}%` }}
                                    />
                                  </div>
                                  <span className="pq-hw-bar-val">
                                    {pt.cpuC128Ms >= 1000
                                      ? `${(pt.cpuC128Ms / 1000).toFixed(2)}s`
                                      : `${pt.cpuC128Ms.toFixed(0)}ms`}
                                  </span>
                                </div>
                              )}
                              <div className="pq-hw-bar-row" style={{ marginTop: "0.2rem" }}>
                                <span className="pq-hw-bar-label">T4 c64</span>
                                <div className="pq-hw-bar-track">
                                  <div
                                    className="pq-hw-bar-fill teal"
                                    style={{ width: `${gpuPct}%` }}
                                  />
                                </div>
                                <span className="pq-hw-bar-val">
                                  {pt.gpuC64Ms >= 1000
                                    ? `${(pt.gpuC64Ms / 1000).toFixed(2)}s`
                                    : `${pt.gpuC64Ms.toFixed(0)}ms`}
                                </span>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                      <div className="pq-hw-note">
                        At <code>N=16, chi=128</code>, Tesla T4 cuts dense-MPS runtime from{" "}
                        <strong>333.79s</strong> to <strong>15.15s</strong> (22.03×). Stretching to{" "}
                        <code>chi=192</code> finishes in <strong>31.91s</strong> (10.09 GiB pool,
                        trunc_err <strong>0.4103</strong>), and scaling out to{" "}
                        <code>N={mpsN20.numQubits}, chi={mpsN20.maxBondDim}</code> finishes in{" "}
                        <strong>{(mpsN20.elapsedMs / 1000).toFixed(2)}s</strong> (
                        <strong>{(mpsN20.poolTotalMb / 1024).toFixed(2)} GiB</strong> pool,
                        best E = <code>{mpsN20.bestEnergy.toFixed(4)}</code>).
                      </div>
                    </div>
                  </div>

                  {/* 2026-12-10 Additions: 3-Body Portfolio HUBO GPU Scaling + 3-Seed T4 Variance */}
                  <div className="pq-hw-two-col" style={{ marginTop: "1.15rem" }}>
                    <div className="pq-hw-panel">
                      <h3>
                        {audience === "plain"
                          ? "3-Body Markowitz Portfolio Optimization on Tesla T4 (16–24 Assets)"
                          : "3-Body Markowitz Portfolio HUBO Scaling (Tesla T4 c64)"}
                      </h3>
                      <p className="pq-hw-panel-sub">
                        {audience === "plain"
                          ? "Slack-free portfolio budgets with cubic sector interaction penalties scale to 24 assets (16.78M states) in 38.80s with 100% valid budgets."
                          : "batch5_portfolio_and_mps_stretch_gpu.json: slack-free budget + cubic sector triads reach 13.99× at 20A and 38.80s (1.06 GiB pool) at 24A."}
                      </p>
                      <div className="pq-mobile-scroll-hint" aria-hidden="true">
                        Swipe table horizontally &rarr;
                      </div>
                      <div className="pq-hw-table-wrap">
                        <table className="pq-hw-table">
                          <thead>
                            <tr>
                              <th>Assets</th>
                              <th>Triads</th>
                              <th>CPU c128</th>
                              <th>T4 c64</th>
                              <th>Speedup</th>
                              <th>Pool / Budget</th>
                            </tr>
                          </thead>
                          <tbody>
                            {portfolioGpu.map((row) => (
                              <tr
                                key={row.numAssets}
                                className={row.numAssets === 24 ? "pq-hw-row-highlight" : ""}
                              >
                                <td>
                                  {row.numAssets}A ({row.dimLabel})
                                </td>
                                <td>{row.numCubicTriads}</td>
                                <td>
                                  {row.cpuC128Ms != null
                                    ? `${(row.cpuC128Ms / 1000).toFixed(2)}s`
                                    : "--"}
                                </td>
                                <td>{(row.gpuC64Ms / 1000).toFixed(2)}s</td>
                                <td>
                                  {row.speedupC64VsCpu != null ? (
                                    <span className="pq-hw-pill gpu">
                                      {row.speedupC64VsCpu.toFixed(2)}×
                                    </span>
                                  ) : (
                                    <span className="pq-hw-pill gpu">GPU-only</span>
                                  )}
                                </td>
                                <td>
                                  {row.poolTotalMb >= 1024
                                    ? `${(row.poolTotalMb / 1024).toFixed(2)} GiB`
                                    : `${row.poolTotalMb.toFixed(1)} MiB`}{" "}
                                  · {row.selectedCount}/{row.budgetK} valid
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="pq-hw-panel">
                      <h3>
                        {audience === "plain"
                          ? "3-Seed GPU Runtime Stability (Seeds 42, 108, 256)"
                          : "3-Seed Tesla T4 BF-DCQO Variance (complex64 on-device xp)"}
                      </h3>
                      <p className="pq-hw-panel-sub">
                        {audience === "plain"
                          ? "Across three independent random seeds, GPU runtimes stay tight around 1.46s at 22 qubits (0.68% variation) and 6.50s at 24 qubits (1.08% variation)."
                          : "multiseed_t4_variance.json: N=22 averages 1.46 +/- 0.01s (0.68% CV, 23.67× mean speedup vs Xeon 34.57s) and N=24 averages 6.50 +/- 0.07s (1.08% CV)."}
                      </p>
                      <div className="pq-mobile-scroll-hint" aria-hidden="true">
                        Swipe table horizontally &rarr;
                      </div>
                      <div className="pq-hw-table-wrap">
                        <table className="pq-hw-table">
                          <thead>
                            <tr>
                              <th>N</th>
                              <th>Mean ± Std</th>
                              <th>CV</th>
                              <th>Range (Min–Max)</th>
                              <th>Mean Speedup</th>
                            </tr>
                          </thead>
                          <tbody>
                            {multiseed.rows.map((row) => (
                              <tr
                                key={row.numQubits}
                                className={
                                  row.numQubits === 22 || row.numQubits === 24
                                    ? "pq-hw-row-highlight"
                                    : ""
                                }
                              >
                                <td>{row.numQubits}Q</td>
                                <td>
                                  {row.meanElapsedMs >= 1000
                                    ? `${(row.meanElapsedMs / 1000).toFixed(2)} ± ${(row.stdElapsedMs / 1000).toFixed(2)}s`
                                    : `${row.meanElapsedMs.toFixed(1)} ± ${row.stdElapsedMs.toFixed(1)}ms`}
                                </td>
                                <td>{row.cvPct.toFixed(2)}%</td>
                                <td>
                                  {row.meanElapsedMs >= 1000
                                    ? `${(row.minElapsedMs / 1000).toFixed(2)}–${(row.maxElapsedMs / 1000).toFixed(2)}s`
                                    : `${row.minElapsedMs.toFixed(1)}–${row.maxElapsedMs.toFixed(1)}ms`}
                                </td>
                                <td>
                                  {row.meanSpeedupVsCpu != null ? (
                                    <span className="pq-hw-pill gpu">
                                      {row.meanSpeedupVsCpu.toFixed(2)}×
                                    </span>
                                  ) : (
                                    <span className="pq-hw-pill gpu">GPU-only</span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {hwTab === "ablation" && (
                <div>
                  <div className="pq-hw-kpi-grid">
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">Repaired Feasibility</div>
                      <div className="pq-hw-kpi-value">100.0%</div>
                      <div className="pq-hw-kpi-sub">Across all 20 multi-scale configurations</div>
                    </div>
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">#1 on 48V / 6Q</div>
                      <div className="pq-hw-kpi-value">F = 67.720</div>
                      <div className="pq-hw-kpi-sub">Adjoint L-BFGS-B PCE vs 68.030 greedy</div>
                    </div>
                    <div className="pq-hw-kpi">
                      <div className="pq-hw-kpi-label">Random Seeds</div>
                      <div className="pq-hw-kpi-value">5 Seeds</div>
                      <div className="pq-hw-kpi-sub">Deterministic seeds 42 through 1024</div>
                    </div>
                    <div className="pq-hw-kpi">
                      <div className="pq-hw-kpi-label">Compression Ratio</div>
                      <div className="pq-hw-kpi-value">8× (48V &rarr; 6Q)</div>
                      <div className="pq-hw-kpi-sub">3-body Pauli correlation encoding</div>
                    </div>
                  </div>

                  <div className="pq-hw-panel">
                    <h3>
                      {audience === "plain"
                        ? "5-Seed Multi-Scale Accuracy (100% Valid Schedules)"
                        : "5-Seed Multi-Scale Ablation (Batch 2 Adjoint L-BFGS-B PCE)"}
                    </h3>
                    <p className="pq-hw-panel-sub">
                      {audience === "plain"
                        ? "Every solver achieves 100% valid schedules after repair. On 48-variable clusters compressed onto 6 qubits, PravahaQ's adjoint PCE ranks #1."
                        : "Across 5 seeds (42..1024), all 20 configurations maintain 100.0% repaired feasibility. Exact analytical adjoint L-BFGS-B MultistagePCE ranks #1 on 48V/6Q (67.720 vs 68.030 greedy, 69.969 SA, 77.312 random)."}
                    </p>
                    <div className="pq-mobile-scroll-hint" aria-hidden="true">
                      Swipe table horizontally &rarr;
                    </div>
                    <div className="pq-hw-table-wrap">
                      <table className="pq-hw-table">
                        <thead>
                          <tr>
                            <th>Scale</th>
                            <th>Method</th>
                            <th>Valid</th>
                            <th>Mean F(x)</th>
                            <th>Hamming</th>
                            <th>p95 Latency</th>
                          </tr>
                        </thead>
                        <tbody>
                          {VERIFIED_HARDWARE_BENCHMARKS.ablationRows.map((row) => (
                            <tr
                              key={`${row.scaleLabel}-${row.solverId}`}
                              className={row.isTopCompressed ? "pq-hw-row-highlight" : ""}
                            >
                              <td className="text-col">{row.scaleLabel}</td>
                              <td className="text-col">
                                {audience === "plain" ? row.plainLabel : row.solverLabel}
                              </td>
                              <td>{row.repairedFeasibilityPct.toFixed(0)}%</td>
                              <td>
                                <strong>{row.meanCostF.toFixed(3)}</strong>
                              </td>
                              <td>{row.meanHamming.toFixed(1)}</td>
                              <td>{row.p95LatencyMs.toFixed(1)}ms</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {hwTab === "zne" && (
                <div className="pq-panel-enter">
                  <div className="pq-hw-kpi-grid">
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">
                        Bias Cut (p_2Q = {zne001.p2q.toFixed(3)})
                      </div>
                      <div className="pq-hw-kpi-value">
                        -{zne001.zneErrorReductionPct.toFixed(1)}%
                      </div>
                      <div className="pq-hw-kpi-sub">
                        {zne001.rawFold1.toFixed(3)} raw &rarr; {zne001.zneExtrapolated.toFixed(3)} Richardson ZNE
                      </div>
                    </div>
                    <div className="pq-hw-kpi highlight">
                      <div className="pq-hw-kpi-label">
                        Bias Cut (p_2Q = {zne005.p2q.toFixed(3)})
                      </div>
                      <div className="pq-hw-kpi-value">
                        -{zne005.zneErrorReductionPct.toFixed(1)}%
                      </div>
                      <div className="pq-hw-kpi-sub">
                        {zne005.rawFold1.toFixed(3)} raw &rarr; {zne005.zneExtrapolated.toFixed(3)} Richardson ZNE
                      </div>
                    </div>
                    <div className="pq-hw-kpi">
                      <div className="pq-hw-kpi-label">Ideal Reference &lt;H&gt;</div>
                      <div className="pq-hw-kpi-value">{zne001.idealExpectation.toFixed(3)}</div>
                      <div className="pq-hw-kpi-sub">O(N · 2<sup>N</sup>) depolarizing + T1/T2 + readout</div>
                    </div>
                    <div className="pq-hw-kpi">
                      <div className="pq-hw-kpi-label">Honest Saturation Point</div>
                      <div className="pq-hw-kpi-value">p_2Q = {zne035.p2q.toFixed(3)}</div>
                      <div className="pq-hw-kpi-sub">
                        ZNE overshoots ({zne035.zneErrorReductionPct.toFixed(2)}%); CVaR_0.25 holds{" "}
                        {zne035.cvarZneAlpha025.toFixed(3)}
                      </div>
                    </div>
                  </div>

                  <div className="pq-hw-panel">
                    <h3>
                      {audience === "plain"
                        ? "Hardware Noise Cleanup (ZNE & CVaR)"
                        : "Hardware-Calibrated Noise & Richardson ZNE Sweep"}
                    </h3>
                    <p className="pq-hw-panel-sub">
                      {audience === "plain"
                        ? "At realistic 0.1% two-qubit gate error, Zero-Noise Extrapolation cuts error by 73.1%. Under severe 3.5% noise, extrapolation saturates honestly."
                        : "O(N · 2ᴺ) depolarizing + T1/T2 + readout channel (ideal <H> = 17.023, folds c=1,3,5): ZNE cuts bias by 73.1% at p_2q=0.001 (19.540 → 17.701) and 52.2% at p_2q=0.005, saturating at p_2q=0.035."}
                    </p>
                    <div className="pq-mobile-scroll-hint" aria-hidden="true">
                      Swipe table horizontally &rarr;
                    </div>
                    <div className="pq-hw-table-wrap">
                      <table className="pq-hw-table">
                        <thead>
                          <tr>
                            <th>p_2Q</th>
                            <th>Ideal &lt;H&gt;</th>
                            <th>Raw (c=1)</th>
                            <th>ZNE (c=0)</th>
                            <th>CVaR+ZNE</th>
                            <th>Bias Cut</th>
                          </tr>
                        </thead>
                        <tbody>
                          {VERIFIED_HARDWARE_BENCHMARKS.zneSweep.map((row) => (
                            <tr
                              key={row.p2q}
                              className={row.p2q === 0.001 ? "pq-hw-row-highlight" : ""}
                            >
                              <td>{row.p2q.toFixed(3)}</td>
                              <td>{row.idealExpectation.toFixed(3)}</td>
                              <td>{row.rawFold1.toFixed(3)}</td>
                              <td>{row.zneExtrapolated.toFixed(3)}</td>
                              <td>{row.cvarZneAlpha025.toFixed(3)}</td>
                              <td>
                                {row.p2q === 0.0 ? (
                                  "--"
                                ) : row.zneErrorReductionPct > 0 ? (
                                  <span className="pq-hw-pill gpu">
                                    -{row.zneErrorReductionPct.toFixed(1)}%
                                  </span>
                                ) : (
                                  <span className="pq-hw-pill warn">
                                    {row.zneErrorReductionPct.toFixed(1)}%
                                  </span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <div className="pq-hw-note caution">
                      <strong>Honest High-Noise Boundary:</strong> At{" "}
                      <code>p_2Q = 0.035</code>, folded circuits approach the maximally mixed state
                      and Richardson ZNE overshoots (<code>28.373 &rarr; 28.894</code>,{" "}
                      <code>-4.59%</code>), while <code>CVaR_0.25</code> tail filtering still retains
                      low-energy samples (<code>16.649</code>).
                    </div>
                  </div>
                </div>
              )}
            </div>
          </section>
        )}

        {/* ================================================================
            VIEW 4: QUICKSTART & CLI (60s Onboarding + Command Builder + Local Dev)
            ================================================================ */}
        {activeView === "quickstart" && (
          <div role="tabpanel" aria-label="Quickstart and CLI">
            <section className="pq-section">
              <div className="pq-section-header">
                <div>
                  <h2>Run PravahaQ Locally in 60 Seconds</h2>
                  <p>
                    Install once, run a deterministic 2-domain demo in under 3 seconds, and inspect verified IBM/IQM/GPU
                    benchmarks straight from your terminal.
                  </p>
                </div>
              </div>

              <div className="pq-qs-steps">
                <div className="pq-qs-step-card">
                  <div className="pq-qs-step-head">
                    <div className="pq-step-num">
                      <span>Step 1</span>
                      <span>Install</span>
                    </div>
                    <button
                      type="button"
                      className="pq-copy-btn dark"
                      onClick={() => handleCopy("install", 'pip install -e ".[dev,quantum]"')}
                    >
                      {copiedKey === "install" ? (
                        <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                      ) : (
                        <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                      )}
                      <span>{copiedKey === "install" ? "Copied" : "Copy"}</span>
                    </button>
                  </div>
                  <h3>Install Package &amp; Quantum Backends</h3>
                  <div className="pq-cmd-line">
                    <code translate="no">pip install -e &quot;.[dev,quantum]&quot;</code>
                  </div>
                </div>

                <div className="pq-qs-step-card">
                  <div className="pq-qs-step-head">
                    <div className="pq-step-num">
                      <span>Step 2</span>
                      <span>Guided Tour</span>
                    </div>
                    <button
                      type="button"
                      className="pq-copy-btn dark"
                      onClick={() => handleCopy("demo", "pravaha-q demo")}
                    >
                      {copiedKey === "demo" ? (
                        <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                      ) : (
                        <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                      )}
                      <span>{copiedKey === "demo" ? "Copied" : "Copy"}</span>
                    </button>
                  </div>
                  <h3>Run 2-Domain Guided Demo (&lt;3s)</h3>
                  <div className="pq-cmd-line">
                    <code translate="no">pravaha-q demo</code>
                  </div>
                </div>

                <div className="pq-qs-step-card">
                  <div className="pq-qs-step-head">
                    <div className="pq-step-num">
                      <span>Step 3</span>
                      <span>Verify</span>
                    </div>
                    <button
                      type="button"
                      className="pq-copy-btn dark"
                      onClick={() => handleCopy("bench", "pravaha-q benchmarks && pravaha-q doctor")}
                    >
                      {copiedKey === "bench" ? (
                        <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                      ) : (
                        <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                      )}
                      <span>{copiedKey === "bench" ? "Copied" : "Copy"}</span>
                    </button>
                  </div>
                  <h3>Inspect Hardware Proof &amp; Diagnostics</h3>
                  <div className="pq-cmd-line">
                    <code translate="no">pravaha-q benchmarks &amp;&amp; pravaha-q doctor</code>
                  </div>
                </div>
              </div>
            </section>

            {/* Interactive 3-Click CLI & Python SDK Command Builder */}
            <section className="pq-section">
              <div className="pq-card">
                <div className="pq-section-header" style={{ marginBottom: "1rem" }}>
                  <div>
                    <h2>Interactive CLI &amp; Python SDK Builder</h2>
                    <p>
                      Pick your problem domain, solver algorithm, and quantum SDK to generate matching copy-pasteable
                      commands.
                    </p>
                  </div>
                </div>

                <div className="pq-qs-builder-controls">
                  <div className="pq-chip-group">
                    <span className="pq-metric-label">1. Problem Domain</span>
                    <div className="pq-chip-row" role="group" aria-label="Problem domain">
                      {QS_DOMAINS.map((d) => (
                        <button
                          key={d.id}
                          type="button"
                          className={`pq-chip-btn ${qsDomain === d.id ? "active" : ""}`}
                          onClick={() => setQsDomain(d.id)}
                        >
                          {d.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="pq-chip-group">
                    <span className="pq-metric-label">2. Optimization Algorithm</span>
                    <div className="pq-chip-row" role="group" aria-label="Optimization algorithm">
                      {QS_ALGORITHMS.map((a) => (
                        <button
                          key={a.id}
                          type="button"
                          className={`pq-chip-btn ${qsAlgorithm === a.id ? "active" : ""}`}
                          onClick={() => setQsAlgorithm(a.id)}
                        >
                          {a.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="pq-chip-group">
                    <span className="pq-metric-label">3. Execution SDK</span>
                    <div className="pq-chip-row" role="group" aria-label="Execution SDK">
                      {QS_SDKS.map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          className={`pq-chip-btn ${qsSdk === s.id ? "active" : ""}`}
                          onClick={() => setQsSdk(s.id)}
                        >
                          {s.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="pq-code-grid" style={{ marginTop: "1.25rem" }}>
                  <div className="pq-code-panel">
                    <div className="pq-code-head">
                      <span>Terminal · pravaha-q CLI</span>
                      <button
                        type="button"
                        className="pq-copy-btn"
                        onClick={() => handleCopy("qs-cli", quickstartSnippets.cli)}
                      >
                        {copiedKey === "qs-cli" ? (
                          <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                        ) : (
                          <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                        )}
                        <span>{copiedKey === "qs-cli" ? "Copied" : "Copy"}</span>
                      </button>
                    </div>
                    <pre className="pq-cli-wrap-pre" translate="no">
                      {quickstartSnippets.cli.split(" ").map((tok, i) => (
                        <span key={`${tok}-${i}`}>
                          {i > 0 ? " " : ""}
                          <span style={{ whiteSpace: "nowrap" }}>{tok}</span>
                        </span>
                      ))}
                    </pre>
                  </div>

                  <div className="pq-code-panel">
                    <div className="pq-code-head">
                      <span>Python SDK · PravahaClient</span>
                      <button
                        type="button"
                        className="pq-copy-btn"
                        onClick={() => handleCopy("qs-py", quickstartSnippets.python)}
                      >
                        {copiedKey === "qs-py" ? (
                          <Check size={13} strokeWidth={2} className="pq-icon" aria-hidden="true" />
                        ) : (
                          <Copy size={13} strokeWidth={1.75} className="pq-icon" aria-hidden="true" />
                        )}
                        <span>{copiedKey === "qs-py" ? "Copied" : "Copy"}</span>
                      </button>
                    </div>
                    <pre translate="no">{quickstartSnippets.python}</pre>
                  </div>
                </div>
              </div>
            </section>

            {/* Local Developer Mode (Optional) — Real Health-Probe Connection State Machine */}
            <section className="pq-section">
              <div className="pq-card pq-local-dev-card">
                <div className="pq-local-dev-head">
                  <div>
                    <div className="pq-metric-label">Local Developer Mode (Optional)</div>
                    <h3>Connect Local FastAPI Backend (<code>http://localhost:8000</code>)</h3>
                    <p>
                      Visitors browsing the hosted site do not need this—the Playground runs a Browser Heuristic
                      Preview locally. Enable this only when running{" "}
                      <code>uvicorn api.main:app --port 8000</code> on your own machine.
                    </p>
                  </div>
                  <button
                    type="button"
                    className={
                      apiStatus === "connected" ? "pq-btn-secondary" : "pq-btn-primary"
                    }
                    disabled={apiStatus === "connecting"}
                    onClick={handleToggleLocalApi}
                  >
                    <span
                      className={`pq-dot ${
                        apiStatus === "connected"
                          ? "live"
                          : apiStatus === "error"
                            ? "error"
                            : "sandbox"
                      }`}
                    />
                    {apiStatus === "connecting"
                      ? "Probing localhost:8000..."
                      : apiStatus === "connected"
                        ? "Disconnect Local FastAPI"
                        : apiStatus === "error"
                          ? "Retry Local FastAPI"
                          : "Connect Local FastAPI"}
                  </button>
                </div>

                {apiStatus === "error" && apiError && (
                  <div
                    role="alert"
                    className="pq-api-banner error pq-panel-enter"
                    style={{ marginTop: "1rem", marginBottom: 0 }}
                  >
                    <span>
                      <strong>Local FastAPI unreachable ({apiError})</strong> Start the local server with{" "}
                      <code>uvicorn api.main:app --port 8000</code>. Playground remains on the Browser Heuristic
                      Preview.
                    </span>
                    <div className="pq-api-banner-actions">
                      <button
                        type="button"
                        className="pq-btn-secondary pq-btn-sm"
                        onClick={handleToggleLocalApi}
                      >
                        Retry Connection
                      </button>
                      <button
                        type="button"
                        className="pq-btn-ghost pq-btn-sm"
                        onClick={() => {
                          setApiStatus("disconnected");
                          setApiError(null);
                        }}
                      >
                        Dismiss
                      </button>
                    </div>
                  </div>
                )}

                {apiStatus === "connected" && (
                  <div
                    role="status"
                    className="pq-api-banner ok pq-panel-enter"
                    style={{ marginTop: "1rem", marginBottom: 0 }}
                  >
                    <span>
                      <strong>Connected to Local FastAPI Control Plane.</strong>{" "}
                      {livePayload ? (
                        <>
                          Execution Mode: <code>{String(livePayload.execution_mode)}</code> · Memory Guard:{" "}
                          <code>{String(livePayload.estimated_memory_mb)} MB</code>
                        </>
                      ) : (
                        <span>Health probe returned HTTP 200 OK.</span>
                      )}
                    </span>
                  </div>
                )}
              </div>
            </section>
          </div>
        )}

        <footer className="pq-footer">
          <span>PravahaQ v0.1.0 · Hybrid Quantum-Classical Optimization &amp; Verification Framework</span>
          <span>
            <a
              href="https://github.com/Pushkar0997/PravahaQ"
              target="_blank"
              rel="noreferrer"
              style={{ color: "var(--accent)", textDecoration: "none", fontWeight: 600 }}
            >
              View Source &amp; Research Paper on GitHub
            </a>
          </span>
        </footer>
      </main>
    </div>
  );
}
