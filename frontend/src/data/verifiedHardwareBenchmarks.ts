import { VerifiedHardwareBenchmarks } from "../types/engine";
import { Utility100qBenchmark } from "../types/utility100q";

/**
 * Verified Hardware Telemetry Artifacts (2026-12-08 & 2026-12-10)
 * ---------------------------------------------------------------
 * Transcribed verbatim from committed JSON outputs in:
 *   - experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json
 *   - experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json
 *   - experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json
 *   - experiments/results/tyrone_runs/summary.json
 *   - experiments/results/tyrone_runs/high_n_bfdcqo_scaling.json
 *   - experiments/results/tyrone_runs_batch2/summary.json
 *   - experiments/results/tyrone_runs_batch2/bfdcqo_n24_gpu.json
 *   - experiments/results/tyrone_runs_batch2/bfdcqo_n26_gpu.json
 *   - experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json
 *   - experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json
 *   - experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json
 *
 * Strictly separated from the interactive browser heuristic preview.
 */
export const VERIFIED_HARDWARE_BENCHMARKS: VerifiedHardwareBenchmarks = {
  provenance: {
    artifactDate: "2026-12-08",
    latestArtifactDate: "2026-12-10",
    tyroneHost: "Tyrone",
    gpuModel: "NVIDIA Tesla T4 (15 GiB VRAM)",
    cpuModel: "96-core Intel Xeon Gold 5220R",
    cupyVersion: "cupy-cuda12x 14.2.0",
    batch1GitSha: "f9a1837",
    batch2GitSha: "314a9d4",
    batch3GitSha: "bbb12ba",
    qpuArtifactPath:
      "experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json",
    iqmArtifactPath:
      "experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json",
    batch3StretchPath:
      "experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json",
    ibmFez10qArtifactPath:
      "experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json",
    batch5PortfolioMpsPath:
      "experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json",
    multiseedVariancePath:
      "experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json",
  },

  ibmQpu: {
    artifactDate: "2026-12-08",
    timestampUtc: "2026-12-08T08:05:35Z",
    sourceArtifact:
      "experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json",
    provider: "ibm_quantum_platform",
    backend: "ibm_marrakesh",
    processor: "IBM Heron r2",
    topology: "156Q Heavy-Hex",
    backendQubits: 156,
    jobId: "dcbrknco36ts73d685m0",
    executionMode: "HARDWARE",
    problemName: "IBM-Smoke-2N-3T-1R",
    problemQubits: 6,
    shots: 512,
    ir1qGates: 129,
    ir2qGates: 90,
    routed2qGates: 165,
    transpiled2qGates: 108,
    transpiledDepth: 241,
    executionTimeMs: 22469.09,
    bestBitstring: "010101",
    bestBitstringCounts: 24,
    optimalProbabilityPct: 4.69,
    optimalRank: 3,
    bestEnergy: 9.386137,
    expectationEnergy: 21.206104,
    rawValid: true,
    operationalCostF: 7.167322,
    hammingRepairDistance: 0,
    topBitstrings: [
      { bitstring: "101001", counts: 46, probabilityPct: 8.98, isRawOptimal: false },
      { bitstring: "101010", counts: 30, probabilityPct: 5.86, isRawOptimal: false },
      { bitstring: "010101", counts: 24, probabilityPct: 4.69, isRawOptimal: true },
      { bitstring: "010110", counts: 23, probabilityPct: 4.49, isRawOptimal: false },
      { bitstring: "011001", counts: 21, probabilityPct: 4.10, isRawOptimal: false },
      { bitstring: "011010", counts: 20, probabilityPct: 3.91, isRawOptimal: false },
      { bitstring: "101000", counts: 19, probabilityPct: 3.71, isRawOptimal: false },
      { bitstring: "100101", counts: 17, probabilityPct: 3.32, isRawOptimal: false },
      { bitstring: "100110", counts: 17, probabilityPct: 3.32, isRawOptimal: false },
      { bitstring: "001010", counts: 15, probabilityPct: 2.93, isRawOptimal: false },
    ],
  },

  iqmQpu: {
    artifactDate: "2026-12-08",
    timestampUtc: "2026-12-08T08:32:28Z",
    sourceArtifact:
      "experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json",
    provider: "iqm_resonance",
    backend: "garnet",
    processor: "IQM Resonance Garnet",
    topology: "20Q Square-Lattice",
    backendQubits: 20,
    jobId: "01a254c8-8f80-724c-b84c-0c87d9f11e2e",
    executionMode: "HARDWARE",
    problemName: "IQM-Smoke-2N-3T-1R",
    problemQubits: 6,
    shots: 256,
    ir1qGates: 129,
    ir2qGates: 90,
    routed2qGates: 163,
    transpiled2qGates: 91,
    transpiledDepth: 145,
    executionTimeMs: 83117.2,
    bestBitstring: "010101",
    bestBitstringCounts: 24,
    optimalProbabilityPct: 9.38,
    optimalRank: 1,
    bestEnergy: 9.386137,
    expectationEnergy: 21.440433,
    rawValid: true,
    operationalCostF: 7.167322,
    hammingRepairDistance: 0,
    topBitstrings: [
      { bitstring: "010101", counts: 24, probabilityPct: 9.38, isRawOptimal: true },
      { bitstring: "010110", counts: 15, probabilityPct: 5.86, isRawOptimal: false },
      { bitstring: "100101", counts: 15, probabilityPct: 5.86, isRawOptimal: false },
      { bitstring: "000100", counts: 14, probabilityPct: 5.47, isRawOptimal: false },
      { bitstring: "000101", counts: 10, probabilityPct: 3.91, isRawOptimal: false },
      { bitstring: "000001", counts: 9, probabilityPct: 3.52, isRawOptimal: false },
      { bitstring: "010100", counts: 9, probabilityPct: 3.52, isRawOptimal: false },
      { bitstring: "010001", counts: 9, probabilityPct: 3.52, isRawOptimal: false },
      { bitstring: "010111", counts: 9, probabilityPct: 3.52, isRawOptimal: false },
      { bitstring: "100001", counts: 8, probabilityPct: 3.13, isRawOptimal: false },
    ],
  },

  ibmFez10q: {
    artifactDate: "2026-12-10",
    timestampUtc: "2026-12-10T08:36:26.068714+00:00",
    sourceArtifact:
      "experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json",
    provider: "ibm_quantum_platform",
    backend: "ibm_fez",
    processor: "IBM Heron r2",
    topology: "156Q Heavy-Hex",
    backendQubits: 156,
    jobId: "dcd696co4aoc73fh4c60",
    executionMode: "HARDWARE",
    isFallback: false,
    problemName: "IBM-Smoke-2N-3T-2R",
    problemQubits: 10,
    shots: 1024,
    ir1qGates: 201,
    ir2qGates: 138,
    routed2qGates: 250,
    transpiled2qGates: 188,
    transpiledDepth: 328,
    median2qError: 0.00268,
    executionTimeMs: 182755.38,
    expectationEnergy: 25.598302,
    hilbertDim: 1024,
    totalFeasibleStates: 26,
    randomFeasibleRatePct: 2.54,
    hardwareRawFeasibleShots: 108,
    hardwareRawFeasibleRatePct: 10.55,
    feasibilityEnrichmentVsRandom: 4.15,
    distinctFeasibleStatesSampled: 25,
    blindSelection: {
      bitstring: "0101011010",
      isingEnergy: 3.091215,
      rawHits: 3,
      rawValid: false,
      repairedBitstring: "0110011010",
      repairedOperationalCostF: 10.106794,
      hammingRepairDistance: 2,
      solverStatus: "FEASIBLE_INCUMBENT",
    },
    validatorPostSelection: {
      bitstring: "0101011001",
      isingEnergy: 6.041,
      operationalCostF: 6.367322,
      rawHits: 4,
      hammingRepairDistance: 0,
      secondOptimumBitstring: "0101101010",
      secondOptimumCostF: 7.581103,
      secondOptimumRawHits: 9,
      costReductionPctVsBlind: 37.0,
    },
  },

  bfDcqoScaling: [
    {
      numQubits: 8,
      statevectorDim: 256,
      dimLabel: "256",
      cpuC128Ms: 13.93,
      gpuC128Ms: 152.28,
      gpuC64Ms: 145.21,
      speedupC64VsCpu: 0.10,
      vramMiB: 5.53,
      bestEnergy: null,
      note: "CPU faster (launch overhead)",
    },
    {
      numQubits: 12,
      statevectorDim: 4096,
      dimLabel: "4.1K",
      cpuC128Ms: 38.36,
      gpuC128Ms: 75.63,
      gpuC64Ms: 64.85,
      speedupC64VsCpu: 0.59,
      vramMiB: 5.53,
      bestEnergy: null,
    },
    {
      numQubits: 16,
      statevectorDim: 65536,
      dimLabel: "65.5K",
      cpuC128Ms: 266.85,
      gpuC128Ms: 209.45,
      gpuC64Ms: 127.80,
      speedupC64VsCpu: 2.09,
      vramMiB: 5.53,
      bestEnergy: null,
      note: "GPU crossover",
    },
    {
      numQubits: 18,
      statevectorDim: 262144,
      dimLabel: "262K",
      cpuC128Ms: 1060.84,
      gpuC128Ms: 861.43,
      gpuC64Ms: 191.78,
      speedupC64VsCpu: 5.53,
      vramMiB: 34.0,
      bestEnergy: -17.4008,
    },
    {
      numQubits: 20,
      statevectorDim: 1048576,
      dimLabel: "1.05M",
      cpuC128Ms: 4881.22,
      gpuC128Ms: 3104.84,
      gpuC64Ms: 594.88,
      speedupC64VsCpu: 8.21,
      vramMiB: 170.0,
      bestEnergy: -14.9807,
    },
    {
      numQubits: 22,
      statevectorDim: 4194304,
      dimLabel: "4.19M",
      cpuC128Ms: 34566.06,
      gpuC128Ms: 13700.17,
      gpuC64Ms: 1620.38,
      speedupC64VsCpu: 21.33,
      vramMiB: 272.02,
      bestEnergy: -18.8434,
      note: "On-device xp diagonal (1.62s vs 34.57s CPU)",
    },
    {
      numQubits: 24,
      statevectorDim: 16777216,
      dimLabel: "16.78M",
      cpuC128Ms: null,
      gpuC128Ms: null,
      gpuC64Ms: 6463.92,
      speedupC64VsCpu: null,
      vramMiB: 1360.02,
      bestEnergy: -23.5932,
      note: "6.46s on Tesla T4",
    },
    {
      numQubits: 26,
      statevectorDim: 67108864,
      dimLabel: "67.11M",
      cpuC128Ms: null,
      gpuC128Ms: null,
      gpuC64Ms: 29757.58,
      speedupC64VsCpu: null,
      vramMiB: 4352.02,
      bestEnergy: -19.2259,
      note: "29.76s, 4.25 GiB VRAM pool",
    },
    {
      numQubits: 27,
      statevectorDim: 134217728,
      dimLabel: "134.22M",
      cpuC128Ms: null,
      gpuC128Ms: null,
      gpuC64Ms: 63233.2,
      speedupC64VsCpu: null,
      vramMiB: 8704.0,
      bestEnergy: -23.4311,
      note: "63.23s, 8.50 GiB VRAM pool",
    },
  ],

  denseMpsCrossover: [
    {
      numQubits: 16,
      chi: 16,
      cpuC128Ms: 712.93,
      gpuC64Ms: 3367.54,
      speedupGpuVsCpu: 0.21,
      truncationError: 1.6576,
      vramMiB: 1374.82,
      autoRouteTarget: "CPU",
    },
    {
      numQubits: 16,
      chi: 32,
      cpuC128Ms: 4315.24,
      gpuC64Ms: 4654.66,
      speedupGpuVsCpu: 0.93,
      truncationError: 1.7421,
      vramMiB: 1374.82,
      autoRouteTarget: "CPU",
    },
    {
      numQubits: 16,
      chi: 64,
      cpuC128Ms: 38449.93,
      gpuC64Ms: 6876.26,
      speedupGpuVsCpu: 5.59,
      truncationError: 1.1019,
      vramMiB: 1374.82,
      autoRouteTarget: "GPU",
    },
    {
      numQubits: 16,
      chi: 128,
      cpuC128Ms: 333792.89,
      gpuC64Ms: 15148.58,
      speedupGpuVsCpu: 22.03,
      truncationError: 1.0426,
      vramMiB: 5470.82,
      autoRouteTarget: "GPU",
    },
    {
      numQubits: 16,
      chi: 192,
      cpuC128Ms: null,
      gpuC64Ms: 31907.62,
      speedupGpuVsCpu: null,
      truncationError: 0.410323,
      vramMiB: 10327.09,
      autoRouteTarget: "GPU",
      note: "31.91s, 10.09 GiB pool (trunc_err 0.4103)",
    },
  ],

  portfolioHuboGpu: [
    {
      numAssets: 16,
      budgetK: 8,
      numCubicTriads: 5,
      statevectorDim: 65536,
      dimLabel: "65.5K",
      cpuC128Ms: 2728.98,
      gpuC64Ms: 778.35,
      speedupC64VsCpu: 3.51,
      poolTotalMb: 4.25,
      bestBitstring: "1011011000110000",
      bestEnergy: -1.35158,
      selectedCount: 7,
      isValidBudget: true,
      expectedReturn: 1.3854,
      portfolioVariance: 0.44264,
    },
    {
      numAssets: 20,
      budgetK: 10,
      numCubicTriads: 6,
      statevectorDim: 1048576,
      dimLabel: "1.05M",
      cpuC128Ms: 38359.77,
      gpuC64Ms: 2742.45,
      speedupC64VsCpu: 13.99,
      poolTotalMb: 68.0,
      bestBitstring: "10110111001001100010",
      bestEnergy: -1.481395,
      selectedCount: 10,
      isValidBudget: true,
      expectedReturn: 1.917,
      portfolioVariance: 0.87121,
    },
    {
      numAssets: 24,
      budgetK: 12,
      numCubicTriads: 8,
      statevectorDim: 16777216,
      dimLabel: "16.78M",
      cpuC128Ms: null,
      gpuC64Ms: 38802.02,
      speedupC64VsCpu: null,
      poolTotalMb: 1088.0,
      bestBitstring: "101101100001010000110011",
      bestEnergy: -1.854029,
      selectedCount: 11,
      isValidBudget: true,
      expectedReturn: 2.305,
      portfolioVariance: 1.17972,
    },
  ],

  denseMpsN20Chi128: {
    sourceArtifact:
      "experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json",
    numQubits: 20,
    maxBondDim: 128,
    achievedMaxBond: 128,
    elapsedMs: 68597.37,
    truncationError: 1.702592,
    expectationEnergy: -10.813595,
    bestEnergy: -22.8451,
    poolTotalMb: 5201.94,
  },

  multiseedT4Variance: {
    artifactDate: "2026-12-08",
    timestampUtc: "2026-12-08T08:37:00.101448+00:00",
    sourceArtifact:
      "experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json",
    gpuModel: "Tesla T4",
    seeds: [42, 108, 256],
    rows: [
      {
        numQubits: 18,
        statevectorDim: 262144,
        dimLabel: "262K",
        meanElapsedMs: 158.23,
        stdElapsedMs: 4.4,
        minElapsedMs: 153.75,
        maxElapsedMs: 162.54,
        cvPct: 2.78,
        meanBestEnergy: -16.621,
        meanSpeedupVsCpu: 6.7,
      },
      {
        numQubits: 20,
        statevectorDim: 1048576,
        dimLabel: "1.05M",
        meanElapsedMs: 387.74,
        stdElapsedMs: 24.22,
        minElapsedMs: 373.51,
        maxElapsedMs: 415.7,
        cvPct: 6.25,
        meanBestEnergy: -16.5875,
        meanSpeedupVsCpu: 12.59,
      },
      {
        numQubits: 22,
        statevectorDim: 4194304,
        dimLabel: "4.19M",
        meanElapsedMs: 1460.17,
        stdElapsedMs: 9.93,
        minElapsedMs: 1450.71,
        maxElapsedMs: 1470.51,
        cvPct: 0.68,
        meanBestEnergy: -18.8555,
        meanSpeedupVsCpu: 23.67,
      },
      {
        numQubits: 24,
        statevectorDim: 16777216,
        dimLabel: "16.78M",
        meanElapsedMs: 6503.4,
        stdElapsedMs: 70.46,
        minElapsedMs: 6446.57,
        maxElapsedMs: 6582.24,
        cvPct: 1.08,
        meanBestEnergy: -22.218,
        meanSpeedupVsCpu: null,
      },
    ],
  },

  ablationRows: [
    {
      scaleLabel: "Small-Direct-8Q",
      solverId: "exact_spectral",
      solverLabel: "StructuredExact",
      plainLabel: "Exact Exhaustive Reference",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 7.030,
      meanHamming: 0.0,
      p95LatencyMs: 1.68,
    },
    {
      scaleLabel: "Small-Direct-8Q",
      solverId: "bf_dcqo_iter4",
      solverLabel: "BF-DCQO (4 imp)",
      plainLabel: "Counterdiabatic Quantum",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 7.709,
      meanHamming: 0.0,
      p95LatencyMs: 3835.54,
    },
    {
      scaleLabel: "Medium-Direct-12Q",
      solverId: "exact_spectral",
      solverLabel: "StructuredExact",
      plainLabel: "Exact Exhaustive Reference",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 7.252,
      meanHamming: 0.0,
      p95LatencyMs: 2.72,
    },
    {
      scaleLabel: "Medium-Direct-12Q",
      solverId: "bf_dcqo_iter4",
      solverLabel: "BF-DCQO (4 imp)",
      plainLabel: "Counterdiabatic Quantum",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 7.904,
      meanHamming: 0.0,
      p95LatencyMs: 3941.03,
    },
    {
      scaleLabel: "Large-Compressed-48V-6Q",
      solverId: "multistage_pce",
      solverLabel: "MultistagePCE (L-BFGS-B)",
      plainLabel: "Compressed 6Q Adjoint PCE (#1)",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 67.720,
      meanHamming: 7.8,
      p95LatencyMs: 1371.01,
      isTopCompressed: true,
    },
    {
      scaleLabel: "Large-Compressed-48V-6Q",
      solverId: "greedy_repair",
      solverLabel: "Greedy + Repair",
      plainLabel: "Joint Greedy Heuristic",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 68.030,
      meanHamming: 0.0,
      p95LatencyMs: 1.71,
    },
    {
      scaleLabel: "Large-Compressed-48V-6Q",
      solverId: "simulated_annealing",
      solverLabel: "Simulated Annealing",
      plainLabel: "Classical Thermal Annealing",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 69.969,
      meanHamming: 7.4,
      p95LatencyMs: 255.57,
    },
    {
      scaleLabel: "Large-Compressed-48V-6Q",
      solverId: "random_repair",
      solverLabel: "Random + Repair",
      plainLabel: "Random Guess + Repair",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 77.312,
      meanHamming: 13.8,
      p95LatencyMs: 116.78,
    },
    {
      scaleLabel: "Industrial-Compressed-84V-7Q",
      solverId: "simulated_annealing",
      solverLabel: "Simulated Annealing",
      plainLabel: "Classical Thermal Annealing",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 101.692,
      meanHamming: 5.8,
      p95LatencyMs: 129.79,
    },
    {
      scaleLabel: "Industrial-Compressed-84V-7Q",
      solverId: "greedy_repair",
      solverLabel: "Greedy + Repair",
      plainLabel: "Joint Greedy Heuristic",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 102.141,
      meanHamming: 0.0,
      p95LatencyMs: 2.73,
    },
    {
      scaleLabel: "Industrial-Compressed-84V-7Q",
      solverId: "multistage_pce",
      solverLabel: "MultistagePCE (L-BFGS-B)",
      plainLabel: "Compressed 7Q Adjoint PCE",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 103.952,
      meanHamming: 8.8,
      p95LatencyMs: 1945.01,
    },
    {
      scaleLabel: "Industrial-Compressed-84V-7Q",
      solverId: "random_repair",
      solverLabel: "Random + Repair",
      plainLabel: "Random Guess + Repair",
      runs: 5,
      repairedFeasibilityPct: 100.0,
      meanCostF: 110.022,
      meanHamming: 27.4,
      p95LatencyMs: 38.74,
    },
  ],

  zneSweep: [
    {
      p2q: 0.0,
      idealExpectation: 17.023,
      rawFold1: 17.115,
      zneExtrapolated: 17.200,
      cvarZneAlpha025: 11.479,
      zneErrorReductionPct: -92.96,
    },
    {
      p2q: 0.001,
      idealExpectation: 17.023,
      rawFold1: 19.540,
      zneExtrapolated: 17.701,
      cvarZneAlpha025: 11.191,
      zneErrorReductionPct: 73.08,
    },
    {
      p2q: 0.005,
      idealExpectation: 17.023,
      rawFold1: 22.691,
      zneExtrapolated: 19.734,
      cvarZneAlpha025: 10.781,
      zneErrorReductionPct: 52.18,
    },
    {
      p2q: 0.01,
      idealExpectation: 17.023,
      rawFold1: 25.097,
      zneExtrapolated: 22.914,
      cvarZneAlpha025: 11.946,
      zneErrorReductionPct: 27.04,
    },
    {
      p2q: 0.02,
      idealExpectation: 17.023,
      rawFold1: 27.467,
      zneExtrapolated: 27.191,
      cvarZneAlpha025: 14.970,
      zneErrorReductionPct: 2.64,
    },
    {
      p2q: 0.035,
      idealExpectation: 17.023,
      rawFold1: 28.373,
      zneExtrapolated: 28.894,
      cvarZneAlpha025: 16.649,
      zneErrorReductionPct: -4.59,
    },
  ],
};

/**
 * Live 100-Qubit IBM Heron r2 (`ibm_kingston`) + 100Q Tyrone Tesla T4 MPS Portfolio Utility
 * -----------------------------------------------------------------------------------------
 * Transcribed verbatim from:
 *   - experiments/results/qpu_runs/utility_100q_ibm_kingston_hardware_20261222T082655Z.json
 *   - experiments/results/tyrone_runs_batch2/tyrone_100q_mps_portfolio.json
 */
export const VERIFIED_UTILITY_100Q_BENCHMARK: Utility100qBenchmark = {
  schema_version: "pravahaq.utility_100q_portfolio.v1",
  timestamp_utc: "2026-12-22T08:26:55.974171+00:00",
  execution_mode: "HARDWARE",
  is_fallback: false,
  backend_name: "ibm_kingston",
  num_qubits: 100,
  budget_k: 35,
  seed: 42,
  hardware_metrics: {
    median_2q_error: 0.001882,
    native_edge_count: 107,
    native_triad_count: 30,
  },
  iterations: [
    {
      iteration: 0,
      job_id: "dcl38f4f4m3s73ch18h0",
      shots: 2048,
      transpiled_depth: 41,
      transpiled_2q_gates: 330,
      lagrange_mu: 0.092122,
      raw_mean_cardinality: 46.168,
      raw_exact_k_rate_pct: 0.1953,
      raw_best_objective: 5.653596,
      raw_mean_objective: 15.366873,
      raw_cvar10_objective: 9.517181,
      repaired_best_objective: 2.725132,
      repaired_mean_objective: 5.138947,
      repaired_cvar10_objective: 3.614219,
      repaired_best_return: 4.845224,
      repaired_best_vol: 3.877169,
      repaired_best_sharpe: 1.249681,
      mean_repair_hamming: 11.1836,
      elapsed_s: 7.3127,
    },
    {
      iteration: 1,
      job_id: "dcl38hcs3rfc73bd30gg",
      shots: 2048,
      transpiled_depth: 40,
      transpiled_2q_gates: 330,
      lagrange_mu: 0.371321,
      raw_mean_cardinality: 29.2119,
      raw_exact_k_rate_pct: 3.8086,
      raw_best_objective: 0.17757,
      raw_mean_objective: 4.988772,
      raw_cvar10_objective: 1.765101,
      repaired_best_objective: 2.905164,
      repaired_mean_objective: 5.979043,
      repaired_cvar10_objective: 4.032844,
      repaired_best_return: 4.716589,
      repaired_best_vol: 3.894988,
      repaired_best_sharpe: 1.210938,
      mean_repair_hamming: 6.1982,
      elapsed_s: 8.0894,
    },
  ],
  classical_baselines: {
    uniform_random: {
      repaired_mean_objective: 4.851129,
      repaired_best_objective: 2.647295,
    },
    greedy_return_to_vol: {
      objective_value: 1.930126,
      sharpe_proxy: 1.245032,
    },
    simulated_annealing: {
      best_objective: 1.930126,
      mean_objective: 1.93386,
      sharpe_proxy: 1.245032,
      elapsed_ms: 193.676,
    },
    highs_linearized_milp: {
      objective_value: 1.930126,
      sharpe_proxy: 1.245032,
      elapsed_ms: 81.577,
    },
  },
  mps_surrogate: {
    chi_runs: [
      {
        chi: 16,
        backend: "cupy (Tesla T4)",
        elapsed_s: 18.010903,
        vram_mib: 18.129,
        truncation_error: 4.32280674,
        best_repaired_objective: 2.480448,
      },
      {
        chi: 32,
        backend: "cupy (Tesla T4)",
        elapsed_s: 33.448376,
        vram_mib: 21.728,
        truncation_error: 4.86767408,
        best_repaired_objective: 2.728434,
      },
      {
        chi: 64,
        backend: "cupy (Tesla T4)",
        elapsed_s: 71.291638,
        vram_mib: 29.489,
        truncation_error: 4.59019535,
        best_repaired_objective: 2.430376,
      },
    ],
  },
};

export interface Frontier156qSiliconDataset {
  backend: string;
  median2qErrorPct: number;
  marketProvenance: string;
  sp500_100q: {
    qaoaJobId: string;
    qaoaExactKPct: number;
    qaoaRepairedBest: number;
    qaoaRepairedMean: number;
    qaoaDepth: number;
    qaoaCz: number;
    cvarJobIds: string[];
    cvarExactKPct: number;
    cvarEnrichmentVsRandom: number;
    cvarRawStart: number;
    cvarRawEnd: number;
    cvarDropPct: number;
    cvarRepairedBest: number;
    cvarRepairedMean: number;
    cvarSharpe: number;
    cvarDepthRange: string;
    cvarCz: number;
    uniformRandomBest: number;
    classicalExactFullCov: number;
    artifactPath: string;
  };
  sp500_156q_full_chip: {
    jobIds: string[];
    numQubits: number;
    budgetK: number;
    edges: number;
    triads: number;
    czCount: number;
    depthRange: string;
    exactKPct: number;
    enrichmentVsRandom: number;
    cvarRawStart: number;
    cvarRawEnd: number;
    cvarDropPct: number;
    flipsStart: number;
    flipsEnd: number;
    flipsDropPct: number;
    repairedBest: number;
    sharpe: number;
    uniformRandomBest: number;
    classicalExactFullCov: number;
  };
  pce_12q_156assets: {
    compressionRatio: number;
    plaquetteLayout: number[];
    depth: number;
    czCount: number;
    qiskitNumpyEquivErr: number;
    rawJobId: string;
    rawPearsonR: number;
    rawSignAgreePct: number;
    rawRepairedObj: number;
    mitJobId: string;
    mitPearsonR: number;
    mitSignAgreePct: number;
    mitRepairedObj: number;
    mitSharpe: number;
    mitVsRandomPct: number;
    polished25SwapObj: number;
    artifactPath: string;
  };
  liveMitigation: {
    exactIdeal20q: number;
    depth20q: number;
    cz20q: number;
    arms20q: Array<{
      id: string;
      label: string;
      jobId: string;
      measured: number;
      stdErr: number;
      absErr: number;
      errorReductionPct: number;
    }>;
    depth50q: number;
    cz50q: number;
    arms50q: Array<{
      id: string;
      label: string;
      jobId: string;
      exactKPct: number;
      rawCvar10: number;
      repairedBest: number;
      wallTimeS: number;
    }>;
    artifactPath: string;
  };
}

export const VERIFIED_FRONTIER_156Q_SILICON: Frontier156qSiliconDataset = {
  backend: "ibm_kingston",
  median2qErrorPct: 0.1882,
  marketProvenance:
    "156 real S&P-500 equities (499 trading days, 2024-12-23 to 2026-12-21, 10 GICS sectors, 69 empirical 3-body co-crash triads)",
  sp500_100q: {
    qaoaJobId: "dcl3fscs3rfc73bd3880",
    qaoaExactKPct: 0.0244,
    qaoaRepairedBest: 0.400349,
    qaoaRepairedMean: 3.509279,
    qaoaDepth: 61,
    qaoaCz: 332,
    cvarJobIds: [
      "dcl3g7m3bgfs73dr75ig",
      "dcl3gi63bgfs73dr7610",
      "dcl3gl63bgfs73dr764g",
      "dcl3gocs3rfc73bd395g",
    ],
    cvarExactKPct: 8.7402,
    cvarEnrichmentVsRandom: 101.2,
    cvarRawStart: 11.711,
    cvarRawEnd: 2.798,
    cvarDropPct: 76.1,
    cvarRepairedBest: -0.003706,
    cvarRepairedMean: 2.571888,
    cvarSharpe: 2.04,
    cvarDepthRange: "43–44",
    cvarCz: 300,
    uniformRandomBest: 0.55825,
    classicalExactFullCov: -0.415219,
    artifactPath:
      "experiments/results/qpu_runs/frontier_sp500_100q_156q_ibm_kingston_hardware_20261222T084605Z.json",
  },
  sp500_156q_full_chip: {
    jobIds: [
      "dcl3gspkg2os73en6ejg",
      "dcl3h5e3bgfs73dr76s0",
      "dcl3h9e3bgfs73dr7730",
      "dcl3hd63bgfs73dr778g",
    ],
    numQubits: 156,
    budgetK: 50,
    edges: 176,
    triads: 38,
    czCount: 500,
    depthRange: "43–49",
    exactKPct: 3.7598,
    enrichmentVsRandom: 16026,
    cvarRawStart: 55.98,
    cvarRawEnd: 10.679,
    cvarDropPct: 80.9,
    flipsStart: 21.43,
    flipsEnd: 6.84,
    flipsDropPct: 68.1,
    repairedBest: 4.645882,
    sharpe: 1.97,
    uniformRandomBest: 5.380227,
    classicalExactFullCov: 3.345258,
  },
  pce_12q_156assets: {
    compressionRatio: 13.0,
    plaquetteLayout: [3, 16, 23, 24, 25, 26, 27, 17, 7, 6, 5, 4],
    depth: 42,
    czCount: 33,
    qiskitNumpyEquivErr: 4.78e-11,
    rawJobId: "dcl3r8cs3rfc73bd3sug",
    rawPearsonR: 0.9921,
    rawSignAgreePct: 98.72,
    rawRepairedObj: 5.030499,
    mitJobId: "dcl3rcks3rfc73bd3t70",
    mitPearsonR: 0.9958,
    mitSignAgreePct: 98.72,
    mitRepairedObj: 4.820832,
    mitSharpe: 1.8019,
    mitVsRandomPct: -10.4,
    polished25SwapObj: 3.345254,
    artifactPath:
      "experiments/results/qpu_runs/live_12q_pce_156assets_ibm_kingston_hardware_20261222T090713Z.json",
  },
  liveMitigation: {
    exactIdeal20q: -0.457161,
    depth20q: 48,
    cz20q: 76,
    arms20q: [
      {
        id: "raw",
        label: "Raw Unmitigated (L0)",
        jobId: "dcl3r8sf4m3s73ch261g",
        measured: -0.43107,
        stdErr: 0.00408,
        absErr: 0.02609,
        errorReductionPct: 0.0,
      },
      {
        id: "dd_twirl",
        label: "XY4 DD + Pauli Twirling (L0)",
        jobId: "dcl3rcsf4m3s73ch26ag",
        measured: -0.42099,
        stdErr: 0.00465,
        absErr: 0.03617,
        errorReductionPct: -38.66,
      },
      {
        id: "trex_dd_twirl",
        label: "TREX + XY4 DD + Twirling (L1)",
        jobId: "dcl3rgsf4m3s73ch26lg",
        measured: -0.42954,
        stdErr: 0.00471,
        absErr: 0.02762,
        errorReductionPct: -5.88,
      },
      {
        id: "zne_trex_dd_twirl",
        label: "ZNE [1,3,5] + TREX + DD + Twirl (L2)",
        jobId: "dcl3s31kg2os73en73tg",
        measured: -0.44349,
        stdErr: 0.00773,
        absErr: 0.01367,
        errorReductionPct: 47.6,
      },
    ],
    depth50q: 41,
    cz50q: 142,
    arms50q: [
      {
        id: "raw",
        label: "Raw Unmitigated (50Q SamplerV2)",
        jobId: "dcl3s763bgfs73dr7skg",
        exactKPct: 1.98,
        rawCvar10: 1.4811,
        repairedBest: -1.4088,
        wallTimeS: 10.36,
      },
      {
        id: "dd_only",
        label: "XY4 Dynamical Decoupling Only",
        jobId: "dcl3s9ks3rfc73bd3ueg",
        exactKPct: 2.91,
        rawCvar10: 1.2106,
        repairedBest: -1.4507,
        wallTimeS: 10.78,
      },
      {
        id: "dd_twirl",
        label: "XY4 DD + Pauli Gate/Measure Twirling",
        jobId: "dcl3schkg2os73en74b0",
        exactKPct: 1.56,
        rawCvar10: 1.7592,
        repairedBest: -1.5216,
        wallTimeS: 242.34,
      },
    ],
    artifactPath:
      "experiments/results/qpu_runs/live_mitigation_ablation_ibm_kingston_hardware_20261222T091307Z.json",
  },
};
