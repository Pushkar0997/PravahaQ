# PravahaQ (`v0.1.0`)

**Solve hard scheduling, energy-grid, and portfolio constraints across GPUs and real superconducting quantum computers — with a mathematical safety check that never deploys an invalid solution.**

Under the hood, **PravahaQ** is an open-source, domain-agnostic 3-Body HUBO compiler, Bias-Field Digitized Counterdiabatic (`BF-DCQO`), Multistage Pauli Correlation Encoding (`PCE`), and GPU Tensor-Network (`MPS`) benchmarking engine, verified live on **IBM Heron r2 (`ibm_marrakesh` 6Q, `ibm_fez` 10Q)**, **IQM Resonance (`garnet` 6Q)**, and **NVIDIA Tesla T4 GPUs** (up to 27Q statevectors, 24-asset 3-body portfolios, and `N=20, chi=128` dense-MPS).

[Live Interactive Showcase & Hardware Proof](https://pravaha-q.vercel.app) | [LaTeX Paper & Figure Builder](paper/main.tex) | [Mathematical Specification](docs/03_MATHEMATICAL_SPECIFICATION.md) | [Worked 3-Qubit Math Walkthrough](docs/01_VISUAL_MATH_WALKTHROUGH.md) | [12 Executable Quick-Demo Notebooks](#executable-quick-demo-notebooks)

---

## Verified Cross-Vendor QPU & Tesla T4 GPU Benchmarks

Every metric below is read verbatim from committed artifacts under `experiments/results/`.

### 1. Cross-Vendor Live Superconducting QPU Proof (6-Qubit & 10-Qubit Coupled HUBO)

| QPU Backend | Instance / Architecture | Job ID | Shots | Transpiled 2Q / Depth | Raw Optimal / Feasible Share | Operational Cost $F(x)$ | Repair Hamming | Artifact |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **IBM Heron r2 (`ibm_marrakesh`)** | 6Q (`2N-3T-1R`), 156Q Heavy-Hex | `dcbrknco36ts73d685m0` | 512 | 108 / 241 | `24 / 512` (`4.7%`, `"010101"`) | `7.167322` | `0` | [`qpu_smoke_least_busy_20261208T080557Z.json`](experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json) |
| **IQM Resonance (`garnet`)** | 6Q (`2N-3T-1R`), 20Q Square-Lattice | `01a254c8-8f80-724c-b84c-0c87d9f11e2e` | 256 | 91 / 145 | **`24 / 256` (`9.4%`, #1 mode, `"010101"`)** | `7.167322` | `0` | [`iqm_smoke_garnet_20261208T083351Z.json`](experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json) |
| **IBM Heron r2 (`ibm_fez`)** | **10Q (`2N-3T-2R`), 156Q Heavy-Hex** | `dcd696co4aoc73fh4c60` | 1,024 | 188 / 328 | **`108 / 1,024` (`10.55%`) feas (`4.15×` enrichment); opt `"0101011001"` (`4` sh), #2 `"0101101010"` (`9` sh)** | **`6.367322`** | `0` | [`qpu_smoke_least_busy_20261210T083928Z.json`](experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json) |

All three runs executed Paulihedral-compiled BF-DCQO circuits on live hardware (`ExecutionMode.HARDWARE`, `is_fallback=false`) with single-register measurement and big-endian bitstring decoding. On the 10-qubit `ibm_fez` run (`median_2q_error = 0.00268`), only `26 / 1,024` (`2.54%`) states are feasible, yet hardware sampled `108 / 1,024` (`10.55%`) raw feasible shots (`4.15×` enrichment across `25 / 26` distinct feasible states). Because an infeasible state (`"0101011010"`, $E_{\text{Ising}} = 3.091$) sat lower in unbalanced Ising penalty energy than the true feasible optimum ($E_{\text{Ising}} = 6.041$), deterministic validator-filtered post-selection cut operational cost by **`-37.0%`** vs. blind $\arg\min(E_{\text{Ising}})$ + MILP repair (`10.107 -> 6.367`).

### 2. NVIDIA Tesla T4 GPU vs. 96-Core Xeon Gold 5220R (`Tyrone`)

| Benchmark Track | Problem Scale | Xeon CPU (`numpy/c128`) | Tesla T4 (`cupy/c64`) | Observed Speedup / Metric | Source Artifact |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **BF-DCQO Crossover** | $N = 16$ ($65.5\text{K}$ amps) | `266.85 ms` | `127.80 ms` | **`2.09×`** GPU crossover | [`summary.json`](experiments/results/tyrone_runs/summary.json) |
| **BF-DCQO On-Device `xp`** | $N = 22$ ($4.19\text{M}$ amps) | `34.57 s` | `1.62 s` | **`21.33×`** single-seed (`272.0 MiB` pool) | [`bfdcqo_n24_gpu.json`](experiments/results/tyrone_runs_batch2/bfdcqo_n24_gpu.json) |
| **BF-DCQO 3-Seed Stability** | **$N = 22$ / $N = 24$ (seeds `42, 108, 256`)** | `34.57 s` / — | **`1.46 ± 0.01 s`** / **`6.50 ± 0.07 s`** | **`23.67×`** mean at $N=22$ (`0.68%` CV); `1.08%` CV at $N=24$ | [`multiseed_t4_variance.json`](experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json) |
| **BF-DCQO Stretch** | $N = 24$ / $N = 26$ | — | `6.46 s` / `29.76 s` | `16.78M` / `67.11M` amps | [`bfdcqo_n26_gpu.json`](experiments/results/tyrone_runs_batch2/bfdcqo_n26_gpu.json) |
| **BF-DCQO Max T4 Scale** | **$N = 27$ ($134.22\text{M}$ amps)** | — | **`63.23 s`** | `8.50 GiB` pool, $E^* = -23.4311$ | [`batch3_gpu_stretch.json`](experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json) |
| **3-Body Portfolio HUBO GPU** | **16A / 20A / 24A (`5/6/8` triads)** | `2.73 s` / `38.36 s` / — | `0.78 s` / `2.74 s` / **`38.80 s`** | **`3.51×`** (16A), **`13.99×`** (20A), **24A `16.78M` amps (`1.06 GiB` pool)**; all valid budgets | [`batch5_portfolio_and_mps_stretch_gpu.json`](experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json) |
| **Dense-MPS Suite (16 runs)** | $N \in [10,16], \chi \in [16,128]$ | — | — | **`8.85×`** aggregate speedup | [`summary.json`](experiments/results/tyrone_runs_batch2/summary.json) |
| **Dense-MPS Peak** | $N = 16, \chi = 128$ | `333.79 s` | `15.15 s` | **`22.03×`** ($E^* = -22.0112$ exact match) | [`summary.json`](experiments/results/tyrone_runs_batch2/summary.json) |
| **Dense-MPS Stretch** | **$N = 16, \chi = 192$** / **$N = 20, \chi = 128$** | — | **`31.91 s`** / **`68.60 s`** | `10.09 GiB` (`trunc = 0.4103`) / `5.08 GiB` pool | [`batch3_gpu_stretch.json`](experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json) · [`batch5_portfolio_and_mps_stretch_gpu.json`](experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json) |
| **5-Seed Multi-Scale Ablation** | `48V/6Q` (100 total runs) | — | — | **Adjoint `L-BFGS-B` PCE #1 (`67.720`)** vs. greedy (`68.030`), SA (`69.969`), random (`77.312`); `100%` repaired feasibility | [`summary.json`](experiments/results/tyrone_runs_batch2/summary.json) |
| **Hardware-Calibrated ZNE** | $p_{2Q} \in [0.001, 0.005]$ (24 runs) | — | — | **`73.1%`** bias cut at $p_{2Q}=0.001$ (`19.540 -> 17.701` vs. ideal `17.023`); `52.2%` at $p_{2Q}=0.005$ | [`summary.json`](experiments/results/tyrone_runs/summary.json) |

---

## 60-Second Quickstart

### 1. Install
```bash
git clone https://github.com/Pushkar0997/PravahaQ.git
cd PravahaQ
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
pip install -e ".[dev,quantum]"
```

### 2. 5-Line Domain-Agnostic Python Quickstart (Portfolio HUBO with 3-Body Sector Triads)
```python
from pravaha_q.sdk.client import PravahaClient

client = PravahaClient(default_sdk="qiskit")
res = client.optimize_portfolio(
    expected_returns=[0.18, 0.14, 0.21, 0.11, 0.16, 0.19],
    covariance_matrix=[[0.04 if i == j else 0.01 for j in range(6)] for i in range(6)],
    budget_k=3,
    cubic_sector_triads={(0, 1, 2): 0.25},
    algorithm="bf_dcqo",
)
print(res.portfolio_metrics)
```

### 3. Tested CLI Quickstart (`pravaha-q`)
Start with the zero-configuration onboarding commands (`demo`, `benchmarks`, `doctor`), then run custom optimizations or circuit exports:
```bash
# 1. Fast (<3s) 2-part guided tour (6Q Edge-AI + 6-asset Markowitz Portfolio HUBO)
pravaha-q demo

# 2. Inspect live committed QPU (IBM + IQM) and Tesla T4 GPU benchmark tables (--json supported)
pravaha-q benchmarks

# 3. Check local Python runtime, installed SDKs, GPU/CUDA, and QPU env-var presence (zero secret leakage)
pravaha-q doctor

# 4. Coupled Edge-AI + Microgrid BF-DCQO with Richardson ZNE + CVaR mitigation
pravaha-q optimize --domain edge_ai --nodes 2 --tasks 3 --algorithm bf_dcqo --sdk qiskit --mitigation zne_cvar

# 5. Markowitz Portfolio Optimization with slack-free unbalanced budget cap + 3-body cubic triads
pravaha-q optimize --domain portfolio --assets 6 --budget 3 --algorithm bf_dcqo --sdk native

# 6. Export Paulihedral-optimized OpenQASM 3.0 circuit for Heavy-Hex topology
pravaha-q compile --nodes 2 --tasks 3 --target openqasm3 --topology heavy_hex
```

Additional verified CLI modes:
```bash
# Weighted Max-Cut with BF-DCQO
pravaha-q optimize --domain maxcut --nodes 6 --algorithm bf_dcqo --sdk native

# Sub-linear Multistage PCE compression (e.g., 20 variables compressed onto 4 qubits)
pravaha-q optimize --domain edge_ai --nodes 4 --tasks 4 --algorithm pce --qubits 4 --sdk native

# Export NVIDIA CUDA-Q kernel source for 2D grid topology
pravaha-q compile --nodes 2 --tasks 3 --target cudaq --topology grid
```

---

## Honest Limitations & Negative Results

To keep this repository scientifically grounded for quantum computing researchers, we explicitly document where classical baselines or hardware noise currently limit performance:

1. **Small-Instance GPU Overhead:** On small statevectors ($N \le 12$ for `BF-DCQO`) and low-entanglement bond dimensions ($\chi \le 32$ for `MPSSimulator`), CUDA/cuSOLVER kernel launch latency makes the Tesla T4 slower than CPU execution. `MPSSimulator(..., backend="auto")` therefore dispatches to CPU below `AUTO_GPU_BOND_DIM_THRESHOLD = 64` and to GPU at $\chi \ge 64$.
2. **High-Noise ZNE Saturation:** Richardson Zero-Noise Extrapolation (`c = 1, 3, 5`) cuts expectation bias by `73.1%` at $p_{2Q} = 0.001$ and `52.2%` at $p_{2Q} = 0.005$, but saturates and slightly overshoots at $p_{2Q} = 0.035$ (`28.373 -> 28.894`, `-4.59%`) as folded circuits approach the maximally mixed state.
3. **Scale & Classical Competition:** On the `84V/7Q` compressed benchmark, classical `simulated_annealing` (`101.692`) still outperforms `MultistagePCE` (`103.952`). Current live QPU executions (`ibm_marrakesh` 6Q, `iqm_garnet` 6Q, and `ibm_fez` 10Q) are end-to-end hardware validation circuits, not demonstrations of quantum advantage over classical MILP solvers.
4. **Diagonal Ising/HUBO Scope:** PravahaQ's `HUBOPolynomial` → `IsingSpinGlass` pipeline targets diagonal combinatorial optimization — including Edge-AI/Microgrid dispatch, Markowitz Portfolio Optimization, Max-Cut, and combinatorial drug-discovery HUBOs (lattice protein folding, molecular docking, mRNA codon design). It does **not** solve non-diagonal electronic-structure quantum chemistry Hamiltonians (VQE/SQD) without extending the cost operator to general non-commuting Pauli sums.
5. **Cross-Vendor SDK Isolation:** `iqm-client[qiskit]` pins `qiskit==2.1.2` and should be installed in a separate virtual environment from `qiskit-ibm-runtime==0.52.1`.

---

## Architecture & Mathematical Core

PravahaQ maps any up-to-3-body pseudo-Boolean polynomial over $\mathbf{x} \in \{0, 1\}^N$,

$$E_{\text{HUBO}}(\mathbf{x}) = c_0 + \sum_{i} L_i x_i + \sum_{i < j} Q_{ij} x_i x_j + \sum_{i < j < k} T_{ijk} x_i x_j x_k + \Phi_{\text{unbal}}(\mathbf{x}),$$

via the exact affine bijection $x_i = (1 - \hat{Z}_i)/2$ into a 3-local Ising Spin-Glass Hamiltonian:

$$\hat{H}_C = C_0 \hat{I} + \sum_{i} h_i \hat{Z}_i + \sum_{i < j} J_{ij} \hat{Z}_i \hat{Z}_j + \sum_{i < j < k} K_{ijk} \hat{Z}_i \hat{Z}_j \hat{Z}_k.$$

Inequality constraints $g(\mathbf{x}) = C_{\max} - \sum_i w_i x_i \ge 0$ are compiled with **zero slack ancilla qubits** using Montañez-Barrera unbalanced penalization $\Phi_{\text{unbal}}(g) = -\lambda_1 g(\mathbf{x}) + \lambda_2 g(\mathbf{x})^2$.

### Core Execution Regimes
- **BF-DCQO (`src/pravaha_q/algorithms/bf_dcqo.py`):** First-order nested commutator Adiabatic Gauge Potential $\hat{\mathcal{A}}_\lambda^{(1)} = i\alpha_1^*(\lambda)[\hat{H}_{\text{ad}}, \partial_\lambda \hat{H}_{\text{ad}}]$ evaluated analytically, paired with longitudinal bias-field updates across 3–5 impulses (no variational outer loop). Supports dual `numpy`/`cupy` execution with on-device `xp` diagonal evaluation.
- **Multistage PCE (`src/pravaha_q/encodings/pauli_correlation_encoding.py`):** Maps $N$ binary variables onto $n \ll N$ qubits via $k$-body Pauli strings ($k \le 3$) using exact reverse-mode adjoint gradients and `L-BFGS-B` curriculum optimization.
- **IQO-BnB (`src/pravaha_q/algorithms/iqo_branch_and_bound.py`):** Bounded backtracking spin-correlation reduction folding 3-body cubic terms analytically, followed by deterministic feasibility repair (`src/pravaha_q/math_engine/feasibility_repair.py`).
- **MPS Tensor Network (`src/pravaha_q/tensor_network/mps_simulator.py`):** Dual-backend `numpy`/`cupy` Matrix Product State simulator with vectorized batched sampling and $\chi \ge 64$ automatic GPU dispatch.
- **Cross-Vendor Hardware Adapters:** Opt-in, shot-guarded adapters for IBM Quantum Runtime (`src/pravaha_q/solvers/ibm_runtime_hardware.py`, `experiments/run_ibm_qpu_smoke.py`) and IQM Resonance (`src/pravaha_q/solvers/iqm_runtime_hardware.py`, `experiments/run_iqm_qpu_smoke.py`), both defaulting to 0-shot `--dry-run` and requiring explicit `--submit --confirm-live-qpu`.

---

## Repository Structure

```text
PravahaQ/
├── src/pravaha_q/
│   ├── domain/          # Edge-AI/Microgrid twin + generic_hubo.py (Portfolio, Max-Cut, JSON)
│   ├── math_engine/     # 3-Body HUBO, Unbalanced Penalties, Ising Spin Glass, Repair
│   ├── encodings/       # Multistage Pauli Correlation Encoding (PCE) with adjoint gradients
│   ├── algorithms/      # Analytical AGP, BF-DCQO (CPU/GPU), IQO-BnB, CD-WarmQAOA
│   ├── compiler/        # Paulihedral cancellation, Heavy-Hex/Grid routing, OpenQASM 3 & CUDA-Q
│   ├── tensor_network/  # Dual-backend CPU/GPU Matrix Product State (MPS) simulator
│   ├── mitigation/      # Hardware-calibrated noise channels, TREX, Richardson ZNE, CVaR
│   ├── solvers/         # Qiskit v2, PennyLane, Cirq, IBM Runtime, IQM Resonance
│   ├── sdk/client.py    # Domain-agnostic PravahaClient Python SDK
│   └── cli.py           # pravaha-q CLI (demo, benchmarks, doctor, optimize, compile)
├── api/                 # FastAPI REST & telemetry control plane
├── frontend/            # React/TypeScript telemetry & Verified Hardware Proof UI
├── paper/               # LaTeX manuscript (main.tex) + 10-figure deterministic builder
├── experiments/         # Tyrone GPU suite, IBM & IQM QPU smoke CLIs, committed JSON results
├── notebooks/           # 12 executable quick-demo Jupyter notebooks
└── tests/               # Unit, integration, cross-SDK, and property tests
```

---

## Executable Quick-Demo Notebooks

### Core Mathematical & Algorithmic Deep-Dives
1. [`01_Intuition_to_HUBO_and_Ising_Physics.ipynb`](notebooks/01_Intuition_to_HUBO_and_Ising_Physics.ipynb) — Derivation from scheduling to 3-local Ising Spin Glasses and unbalanced penalties.
2. [`02_BF_DCQO_Zero_Variational_Loop_Engine.ipynb`](notebooks/02_BF_DCQO_Zero_Variational_Loop_Engine.ipynb) — Analytical Adiabatic Gauge Potentials and longitudinal bias-field updates.
3. [`03_Pauli_Correlation_Encoding_100Vars_8Qubits.ipynb`](notebooks/03_Pauli_Correlation_Encoding_100Vars_8Qubits.ipynb) — Sub-linear compression of 84 binary variables onto 7 qubits.
4. [`04_IQO_Backtracking_Branch_and_Bound_and_MPS.ipynb`](notebooks/04_IQO_Backtracking_Branch_and_Bound_and_MPS.ipynb) — Correlation rounding, backtracking trees, and MPS tensor networks.
5. [`05_Multi_SDK_Cross_Verification_and_Compiler.ipynb`](notebooks/05_Multi_SDK_Cross_Verification_and_Compiler.ipynb) — Cross-SDK parity across Qiskit v2, PennyLane, and Cirq, plus OpenQASM 3.0 & CUDA-Q export.
6. [`06_Hardware_Noise_ZNE_TREX_and_CVaR_Lab.ipynb`](notebooks/06_Hardware_Noise_ZNE_TREX_and_CVaR_Lab.ipynb) — Noise resilience with ZNE, TREX readout mitigation, and $\text{CVaR}_\alpha$.

### Domain Mini-Projects
7. [`07_MiniProject_LLM_Cluster_Token_Router.ipynb`](notebooks/07_MiniProject_LLM_Cluster_Token_Router.ipynb) — Distributed LLM prefill/decode routing and KV-cache transfers.
8. [`08_MiniProject_Solar_Battery_Microgrid_Arbitrage.ipynb`](notebooks/08_MiniProject_Solar_Battery_Microgrid_Arbitrage.ipynb) — 24-hour solar + BESS microgrid dispatch under time-of-use pricing.
9. [`09_MiniProject_EV_Fleet_V2G_Transformer_Guard.ipynb`](notebooks/09_MiniProject_EV_Fleet_V2G_Transformer_Guard.ipynb) — Coordinating 48 EV chargers on 6 qubits via PCE.
10. [`10_MiniProject_Satellite_Constellation_Downlink.ipynb`](notebooks/10_MiniProject_Satellite_Constellation_Downlink.ipynb) — LEO CubeSat downlink and solar budget scheduling on Cirq.
11. [`11_MiniProject_Chiplet_Thermal_Floorplanning.ipynb`](notebooks/11_MiniProject_Chiplet_Thermal_Floorplanning.ipynb) — 3D IC chiplet thermal throttling via 3-body cubic HUBO couplings.
12. [`12_MiniProject_Disaster_Relief_Drone_Swarm.ipynb`](notebooks/12_MiniProject_Disaster_Relief_Drone_Swarm.ipynb) — Multi-drone medical delivery routing using IQO-BnB.

---

## Full-Stack Control Plane

```bash
# Start FastAPI backend on http://localhost:8000
uvicorn api.main:app --reload --port 8000

# In a second terminal, start the React/TypeScript frontend on http://localhost:5173
cd frontend && npm install && npm run dev
```

---

## References

1. **Cadavid, A. G., et al. (2025).** *Bias-field digitized counterdiabatic quantum optimization.* Physical Review Research, 7(2), L022010.
2. **Romero, S. V., et al. (2025).** *Bias-Field Digitized Counterdiabatic Quantum Algorithm for Higher-Order Binary Optimization.* Kipu Quantum / arXiv:2409.04477.
3. **Usuki, R., Arai, D., Okada, K. N., & Fujii, K. (2026).** *Enhancing Pauli Correlation Encoding for quantum optimization via systematic expressivity analysis.* arXiv:2609.09718.
4. **Sciorilli, M., et al. (2025).** *Towards large-scale quantum optimization solvers with few qubits.* Nature Communications, 16, 476.
5. **Montañez-Barrera, J. A., Willsch, D., & Michielsen, K. (2024).** *Unbalanced penalization: A new approach to encode inequality constraints of combinatorial problems for quantum optimization algorithms.* Quantum Science and Technology, 9(2), 025022.
6. **Egger, D. J., Mareček, J., & Woerner, S. (2021).** *Warm-starting quantum optimization.* Quantum, 5, 479.
7. **Chandarana, P., et al. (2022).** *Digitized-counterdiabatic quantum approximate optimization algorithm.* Physical Review Research, 4(1), 013141.
8. **Barkoutsos, P. K., et al. (2020).** *Improving Variational Quantum Optimization using CVaR.* Quantum, 4, 256.

---

Authored and maintained by **Pushkar Kumar** (Department of CSE, AI & Quantum Technologies, MIT ADT University, Pune). Licensed under [Apache 2.0](LICENSE).
