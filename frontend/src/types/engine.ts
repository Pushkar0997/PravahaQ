export type AlgorithmMode =
  | "bf_dcqo"
  | "pce"
  | "iqo_bnb"
  | "cd_warm_qaoa"
  | "mps";

export type SDKTarget = "qiskit" | "pennylane" | "cirq" | "mps";

export type HardwareTopology = "heavy_hex" | "planar_grid" | "all_to_all";

export type AudienceMode = "plain" | "technical";

export type WorkspaceView = "overview" | "playground" | "hardware" | "quickstart";

export type ScenarioPresetId = "balanced" | "peak" | "cubic_3body" | "overload";

export type HardwareProofTab = "qpu" | "gpu" | "ablation" | "zne";

export type QuickstartDomain = "edge_ai" | "portfolio" | "maxcut" | "json";

export type QuickstartAlgorithm = "bf_dcqo" | "pce" | "iqo_bnb" | "mps";

export type QuickstartSdk = "native" | "qiskit" | "pennylane" | "cirq";

export type ApiConnectionState = "disconnected" | "connecting" | "connected" | "error";

export interface SimulationState {
  numNodes: number;
  numTasks: number;
  numPowerStates: number;
  capacityScale: number;
  algorithm: AlgorithmMode;
  sdk: SDKTarget;
  topology: HardwareTopology;
  pceQubits: number;
  unbalancedLambda1: number;
  unbalancedLambda2: number;
  cvarAlpha: number;
  enableCubic3Body: boolean;
}

export interface TaskRoutingItem {
  id: number;
  task: string;
  workloadType: string;
  nodeIndex: number;
  node: string;
  watts: number;
  latencyMs: number;
  deadlineMs: number;
  valid: boolean;
}

export interface NodeStatusItem {
  id: number;
  name: string;
  modeName: string;
  modeIndex: number;
  loadWatts: number;
  capacityWatts: number;
  utilizationPct: number;
  tariffPerKwh: number;
  overloaded: boolean;
}

export interface BFIterationPoint {
  iter: number;
  energy: number;
  polarization: number;
  mags: number[];
}

export interface ZNEDataPoint {
  scale: number;
  energy: number;
  stdError: number;
}

export interface BaselineComparisonRow {
  method: string;
  plainLabel: string;
  mode: string;
  operationalCost: number;
  costDeltaPct: number;
  feasible: boolean;
  latencyMs: number;
  highlight?: boolean;
}

export interface PhysicsOutput {
  totalBinaryVars: number;
  qubitsExecuted: number;
  isFeasible: boolean;
  solverStatus: "OPTIMAL" | "FEASIBLE_INCUMBENT" | "PROVEN_INFEASIBLE";
  operationalCostF: number | null;
  surrogateEnergyE: number;
  naiveCostF: number;
  costSavingsPct: number;
  hammingRepairDistance: number;
  paulihedralCxBefore: number;
  paulihedralCxAfter: number;
  paulihedralCxSavedPct: number;
  nodes: NodeStatusItem[];
  taskRouting: TaskRoutingItem[];
  couplingMatrix: number[][];
  bfIterations: BFIterationPoint[];
  znePoints: ZNEDataPoint[];
  zneExtrapolated: number;
  zneStdError: number;
  baselines: BaselineComparisonRow[];
  openqasm3: string;
  cudaqCode: string;
}

export interface QpuBitstringCount {
  bitstring: string;
  counts: number;
  probabilityPct: number;
  isRawOptimal: boolean;
}

export interface VerifiedQpuRun {
  artifactDate: string;
  timestampUtc: string;
  sourceArtifact: string;
  provider: string;
  backend: string;
  processor: string;
  topology: string;
  backendQubits: number;
  jobId: string;
  executionMode: "HARDWARE";
  problemName: string;
  problemQubits: number;
  shots: number;
  ir1qGates: number;
  ir2qGates: number;
  routed2qGates: number;
  transpiled2qGates: number;
  transpiledDepth: number;
  executionTimeMs: number;
  bestBitstring: string;
  bestBitstringCounts: number;
  optimalProbabilityPct: number;
  optimalRank: number;
  bestEnergy: number;
  expectationEnergy: number;
  rawValid: boolean;
  operationalCostF: number;
  hammingRepairDistance: number;
  topBitstrings: QpuBitstringCount[];
}

export type VerifiedIbmQpuRun = VerifiedQpuRun;

export interface VerifiedIbmFez10qRun {
  artifactDate: string;
  timestampUtc: string;
  sourceArtifact: string;
  provider: string;
  backend: string;
  processor: string;
  topology: string;
  backendQubits: number;
  jobId: string;
  executionMode: "HARDWARE";
  isFallback: boolean;
  problemName: string;
  problemQubits: number;
  shots: number;
  ir1qGates: number;
  ir2qGates: number;
  routed2qGates: number;
  transpiled2qGates: number;
  transpiledDepth: number;
  median2qError: number;
  executionTimeMs: number;
  expectationEnergy: number;
  hilbertDim: number;
  totalFeasibleStates: number;
  randomFeasibleRatePct: number;
  hardwareRawFeasibleShots: number;
  hardwareRawFeasibleRatePct: number;
  feasibilityEnrichmentVsRandom: number;
  distinctFeasibleStatesSampled: number;
  blindSelection: {
    bitstring: string;
    isingEnergy: number;
    rawHits: number;
    rawValid: boolean;
    repairedBitstring: string;
    repairedOperationalCostF: number;
    hammingRepairDistance: number;
    solverStatus: string;
  };
  validatorPostSelection: {
    bitstring: string;
    isingEnergy: number;
    operationalCostF: number;
    rawHits: number;
    hammingRepairDistance: number;
    secondOptimumBitstring: string;
    secondOptimumCostF: number;
    secondOptimumRawHits: number;
    costReductionPctVsBlind: number;
  };
}

export interface PortfolioHuboGpuPoint {
  numAssets: number;
  budgetK: number;
  numCubicTriads: number;
  statevectorDim: number;
  dimLabel: string;
  cpuC128Ms: number | null;
  gpuC64Ms: number;
  speedupC64VsCpu: number | null;
  poolTotalMb: number;
  bestBitstring: string;
  bestEnergy: number;
  selectedCount: number;
  isValidBudget: boolean;
  expectedReturn: number;
  portfolioVariance: number;
}

export interface DenseMpsN20StretchPoint {
  sourceArtifact: string;
  numQubits: number;
  maxBondDim: number;
  achievedMaxBond: number;
  elapsedMs: number;
  truncationError: number;
  expectationEnergy: number;
  bestEnergy: number;
  poolTotalMb: number;
}

export interface MultiseedT4VariancePoint {
  numQubits: number;
  statevectorDim: number;
  dimLabel: string;
  meanElapsedMs: number;
  stdElapsedMs: number;
  minElapsedMs: number;
  maxElapsedMs: number;
  cvPct: number;
  meanBestEnergy: number;
  meanSpeedupVsCpu: number | null;
}

export interface MultiseedT4VarianceSuite {
  artifactDate: string;
  timestampUtc: string;
  sourceArtifact: string;
  gpuModel: string;
  seeds: number[];
  rows: MultiseedT4VariancePoint[];
}

export interface BfDcqoScalingPoint {
  numQubits: number;
  statevectorDim: number;
  dimLabel: string;
  cpuC128Ms: number | null;
  gpuC128Ms: number | null;
  gpuC64Ms: number;
  speedupC64VsCpu: number | null;
  vramMiB: number;
  bestEnergy: number | null;
  note?: string;
}

export interface DenseMpsCrossoverPoint {
  numQubits: number;
  chi: number;
  cpuC128Ms: number | null;
  gpuC64Ms: number;
  speedupGpuVsCpu: number | null;
  truncationError: number;
  vramMiB: number;
  autoRouteTarget: "CPU" | "GPU";
  note?: string;
}

export interface VerifiedAblationRow {
  scaleLabel: string;
  solverId: string;
  solverLabel: string;
  plainLabel: string;
  runs: number;
  repairedFeasibilityPct: number;
  meanCostF: number;
  meanHamming: number;
  p95LatencyMs: number;
  isTopCompressed?: boolean;
}

export interface VerifiedZnePoint {
  p2q: number;
  idealExpectation: number;
  rawFold1: number;
  zneExtrapolated: number;
  cvarZneAlpha025: number;
  zneErrorReductionPct: number;
}

export interface VerifiedHardwareBenchmarks {
  provenance: {
    artifactDate: string;
    latestArtifactDate: string;
    tyroneHost: string;
    gpuModel: string;
    cpuModel: string;
    cupyVersion: string;
    batch1GitSha: string;
    batch2GitSha: string;
    batch3GitSha: string;
    qpuArtifactPath: string;
    iqmArtifactPath: string;
    batch3StretchPath: string;
    ibmFez10qArtifactPath: string;
    batch5PortfolioMpsPath: string;
    multiseedVariancePath: string;
  };
  ibmQpu: VerifiedQpuRun;
  iqmQpu: VerifiedQpuRun;
  ibmFez10q: VerifiedIbmFez10qRun;
  bfDcqoScaling: BfDcqoScalingPoint[];
  denseMpsCrossover: DenseMpsCrossoverPoint[];
  portfolioHuboGpu: PortfolioHuboGpuPoint[];
  denseMpsN20Chi128: DenseMpsN20StretchPoint;
  multiseedT4Variance: MultiseedT4VarianceSuite;
  ablationRows: VerifiedAblationRow[];
  zneSweep: VerifiedZnePoint[];
}
