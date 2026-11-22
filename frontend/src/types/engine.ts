export type AlgorithmMode =
  | "bf_dcqo"
  | "pce"
  | "iqo_bnb"
  | "cd_warm_qaoa"
  | "mps";

export type SDKTarget = "qiskit" | "pennylane" | "cirq" | "mps";

export type HardwareTopology = "heavy_hex" | "planar_grid" | "all_to_all";

export type AudienceMode = "plain" | "technical";

export type ScenarioPresetId = "balanced" | "peak" | "overload";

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
