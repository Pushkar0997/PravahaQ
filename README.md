<div align="center">

# PravahaQ

**प्रवाह (Pravaha) · `v0.1.0`**

### Hybrid quantum & GPU combinatorial candidate generator paired with a deterministic classical feasibility verifier — tested live on 4 superconducting QPUs (up to 156 qubits) and NVIDIA Tesla T4 GPUs.

[![CI Verification Matrix](https://github.com/Pushkar0997/PravahaQ/actions/workflows/ci-verification-matrix.yml/badge.svg)](https://github.com/Pushkar0997/PravahaQ/actions/workflows/ci-verification-matrix.yml)
[![Benchmark Regression Guard](https://github.com/Pushkar0997/PravahaQ/actions/workflows/benchmark-regression-guard.yml/badge.svg)](https://github.com/Pushkar0997/PravahaQ/actions/workflows/benchmark-regression-guard.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0F172A?style=flat&logo=python&logoColor=white)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-0F766E?style=flat)](LICENSE)
[![Live Showcase](https://img.shields.io/badge/Live_Showcase-pravaha--q.vercel.app-0F766E?style=flat&logo=vercel&logoColor=white)](https://pravaha-q.vercel.app)
[![Hardware Verified](https://img.shields.io/badge/QPUs-IBM_Heron_r2_%2B_IQM_Garnet-0F172A?style=flat)](#1-cross-vendor-live-superconducting-qpu-proof-6-qubit--10-qubit-coupled-hubo)

<p>
  <a href="https://pravaha-q.vercel.app"><strong>Live Interactive Showcase &amp; Hardware Proof</strong></a> ·
  <a href="#run-in-60-seconds">60-Second Quickstart</a> ·
  <a href="#verified-cross-vendor-qpu--tesla-t4-gpu-benchmarks">Hardware Benchmarks</a> ·
  <a href="paper/main.tex">LaTeX Paper &amp; Figure Builder</a> ·
  <a href="docs/03_MATHEMATICAL_SPECIFICATION.md">Mathematical Specification</a> ·
  <a href="docs/01_VISUAL_MATH_WALKTHROUGH.md">Worked 3-Qubit Math Walkthrough</a> ·
  <a href="#executable-quick-demo-notebooks">12 Executable Quick-Demo Notebooks</a>
</p>

</div>

---

## What This Is / What This Is Not

| What PravahaQ **Is** | What PravahaQ **Is Not** |
| :--- | :--- |
| A **domain-agnostic 3-body HUBO compiler & hybrid solver engine** (`BF-DCQO`, `CVaR-BF-DCQO`, `Multistage PCE`, `IQO-BnB`, CuPy `MPS`) with an independent **HiGHS MILP feasibility validator & repair layer**. | **Not** a claim of quantum advantage over classical MILP/SA (every live QPU benchmark reports exact classical `HiGHS`/`SA` bounds side by side). |
| **Verified on live silicon & GPUs** — committed verbatim JSON artifacts from **4 superconducting QPUs** (`ibm_kingston` 156Q/100Q/50Q/20Q/12Q, `ibm_fez` 10Q, `ibm_marrakesh` 6Q, `iqm_garnet` 6Q) + NVIDIA Tesla T4 GPUs. | **Not** a hosted SaaS or BYOK web dashboard — [`pravaha-q.vercel.app`](https://pravaha-q.vercel.app) is a zero-login technical showcase + browser heuristic preview; heavy solving runs locally via Python/CLI. |
| Targets **diagonal combinatorial HUBOs** (Edge-AI/Microgrid dispatch, Markowitz portfolios with 3-body coskewness triads, Max-Cut, custom JSON). | **Not** a non-diagonal electronic-structure quantum chemistry solver (VQE/SQD). |

---

## Run in 60 Seconds

```bash
git clone https://github.com/Pushkar0997/PravahaQ.git
cd PravahaQ
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,quantum]"

# 1. Zero-config 2-domain guided tour (<3s: 6Q Edge-AI + 6-asset 3-body Portfolio)
pravaha-q demo

# 2. Print verbatim committed IBM/IQM QPU & Tesla T4 GPU benchmark tables (--json supported)
pravaha-q benchmarks

# 3. Verify local Python, SDKs, CUDA GPU, and QPU env-var readiness (zero secret leakage)
pravaha-q doctor
```

<div align="center">

<a href="https://pravaha-q.vercel.app">
  <img src="frontend/public/og-pravahaq.png" alt="PravahaQ — Hybrid HPC-Quantum Optimization Engine verified on IBM Heron r2, IQM Garnet, and NVIDIA Tesla T4 GPUs" width="100%" />
</a>

*Open the zero-login showcase at [**pravaha-q.vercel.app**](https://pravaha-q.vercel.app) — toggle **Plain English** or **Quantum & Math**, test 4 live constraint scenarios, and audit every raw QPU Job ID.*

</div>

---

### At a Glance — Verified Empirical Highlights

| Full-Chip 156Q & 100Q S&P-500 (`ibm_kingston`) | Live 10Q `ibm_fez` & 6Q Parity | Tesla T4 GPU Scaling (`Tyrone`) | Engineering & Verification Bar |
| :---: | :---: | :---: | :---: |
| **`16,026×` (156Q) · `101.2×` (100Q) exact-$K$** | **`4.15×` / `-37.0%` & `"010101"`** | **`100Q` MPS · `23.67×` (`N=22`)** | **`111 / 111` tests · `100%` feasible** |
| Real S&P-500 equities (`0.188%` 2Q err, `XY4` DD + Twirling, depth `43–49`, `0` SWAPs): `CVaR-BF-DCQO` crushed live `100Q QAOA` (`-0.004` vs `+0.400`, Sharpe `2.04`) and converged `-80.9%` on all **156 qubits** | `ibm_fez` 10Q validator post-selection cut cost `-37.0%` (`10.107 → 6.367`); 6Q exact `"010101"` (`Hamming 0`) on `ibm_marrakesh` & `iqm_garnet` (`-39.8%` depth) | **100Q MPS** (`χ=64`, `71.3s`, `29.5 MiB`), **`N=27`** (`134.2M` amps, `63.23s`), **`24A`** 3-body portfolio (`38.80s`), **`χ=192`** dense-MPS | Deterministic HiGHS MILP repair, `0` synthetic paper figures, `0` `--strict-warn` findings, real S&P-500 snapshot for `ViniyoQ`/`PramitiQ` |

---

## Why PravahaQ Exists (The Unbalanced Penalty Trap)

Real engineering optimization — GPU cluster routing, microgrid thermal dispatch, or sector-constrained portfolios — comes with **hard physical limits**. Encoding those inequalities into a quantum Ising Hamiltonian with zero slack qubits (Montañez-Barrera unbalanced penalization) saves qubits, but exposes a practical failure mode on real noisy hardware:

1. **Penalty Misranking on Live QPUs:** An infeasible bitstring can sit at a *lower* Ising penalty energy $E_{\text{Ising}}$ than the true feasible optimum. On our live 10-qubit **`ibm_fez`** run (`dcd696co4aoc73fh4c60`), the infeasible state `"0101011010"` had $E_{\text{Ising}} = 3.091$, whereas the exact feasible global optimum `"0101011001"` sat at $E_{\text{Ising}} = 6.041$.
2. **Why Blind Energy Minimization Fails:** Taking raw $\arg\min(E_{\text{Ising}})$ and applying post-hoc MILP repair yielded an operational cost of **`10.107`**.
3. **PravahaQ's 2-Layer Separation:** PravahaQ separates **quantum/GPU candidate sampling** (`BF-DCQO`, `PCE`, `IQO-BnB`, `MPS`) from **independent feasibility verification + deterministic HiGHS MILP repair**. Filtering the exact same `ibm_fez` shot histogram through the feasibility validator recovered `"0101011001"` directly (`Hamming 0`), cutting operational cost by **`-37.0%`** (`10.107 → 6.367`).

```mermaid
flowchart LR
    A["Problem Spec<br/>Edge-AI · Portfolio · Max-Cut · JSON"] --> B["Vaisheshika 3-Body HUBO<br/>+ Unbalanced Penalty (0 Slack)"]
    B --> C["Quantum / GPU Solvers<br/>BF-DCQO · Multistage PCE · IQO-BnB · MPS"]
    C --> D["Execution Backends<br/>IBM Heron r2 · IQM Garnet · Tesla T4 CuPy"]
    D --> E["Independent Feasibility Validator<br/>+ Deterministic HiGHS MILP Repair"]
    E --> F["Certified Feasible Output<br/>100% Valid · Verbatim JSON Proof"]
```

---

## 30-Second Interactive Walkthrough (Zero Login)

Inspect every hardware result and feel the constraint engine live in your browser at **[https://pravaha-q.vercel.app](https://pravaha-q.vercel.app)** — **zero signup, zero BYOK key walls, zero faked hardware runs**:

1. **Overview (`#overview`):** Switch between **Plain English** and **Quantum & Math** in the top bar. Click **Stages 1–4** in the pipeline diagram to inspect how raw physical limits compile into a 3-local Ising spin glass and pass through deterministic verification.
2. **Playground (`#playground`):** Toggle across **4 contrasting presets** — *Balanced Load*, *Peak AI Traffic*, *3-Body Cubic Spike* (activates `T_ijk` cubic couplings directly), and *Thermal Overload* (`PROVEN_INFEASIBLE` honest rejection) — or click **Connect Local FastAPI** (`localhost:8000`) to sync with the full local Python solver.
3. **Hardware Proof (`#hardware-proof`):** Audit verbatim JSON results across 4 sub-tabs (**Cross-Vendor QPUs**, **Tesla T4 GPU Scaling**, **5-Seed Ablations**, **ZNE Noise Limits**). Toggle the interactive **`ibm_fez` 10Q Validator Post-Selection vs. Blind `argmin(E_ising)`** comparator (`10.107 → 6.367`, `-37.0%`) and 1-click copy any raw IBM or IQM Job ID.
4. **Quickstart & CLI (`#quickstart`):** Copy the verified 60-second `pravaha-q` CLI or 5-line `PravahaClient` Python snippet to run locally.

---

## Verified Cross-Vendor QPU & Tesla T4 GPU Benchmarks

Every metric below is read verbatim from committed artifacts under `experiments/results/`.

### 1. Cross-Vendor Live Superconducting QPU Proof (6-Qubit & 10-Qubit Coupled HUBO)

| QPU Backend | Instance / Architecture | Job ID | Shots | Transpiled 2Q / Depth | Raw Optimal / Feasible Share | Operational Cost $F(x)$ | Repair Hamming | Artifact |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **IBM Heron r2 (`ibm_marrakesh`)** | 6Q (`2N-3T-1R`), 156Q Heavy-Hex | `dcbrknco36ts73d685m0` | 512 | 108 / 241 | `24 / 512` (`4.7%`, `"010101"`) | `7.167322` | `0` | [`qpu_smoke_least_busy_20261208T080557Z.json`](experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json) |
| **IQM Resonance (`garnet`)** | 6Q (`2N-3T-1R`), 20Q Square-Lattice | `01a254c8-8f80-724c-b84c-0c87d9f11e2e` | 256 | 91 / 145 | **`24 / 256` (`9.4%`, #1 mode, `"010101"`)** | `7.167322` | `0` | [`iqm_smoke_garnet_20261208T083351Z.json`](experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json) |
| **IBM Heron r2 (`ibm_fez`)** | **10Q (`2N-3T-2R`), 156Q Heavy-Hex** | `dcd696co4aoc73fh4c60` | 1,024 | 188 / 328 | **`108 / 1,024` (`10.55%`) feas (`4.15×` enrichment); opt `"0101011001"` (`4` sh), #2 `"0101101010"` (`9` sh)** | **`6.367322`** | `0` | [`qpu_smoke_least_busy_20261210T083928Z.json`](experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json) |
| **IBM Heron r2 (`ibm_kingston`)** | **100Q Portfolio (`N=100, K=35`), 156Q Heavy-Hex (`0.188%` 2Q err)** | `dcl38f4f4m3s73ch18h0` · `dcl38hcs3rfc73bd30gg` | 2,048 × 2 iters | **330 / 41 → 40** *(0 SWAPs)* | **Iter 0 → 1: exact-$K$ `0.20% → 3.81%` (`19.5×` jump, `44.1×` vs random); repair flips `11.18 → 6.20` (`-44.6%`)** | **`2.725`** *(Sharpe `1.250`)* | `6.20` mean | [`utility_100q_ibm_kingston_hardware_20261222T082655Z.json`](experiments/results/qpu_runs/utility_100q_ibm_kingston_hardware_20261222T082655Z.json) |
| **IBM Heron r2 (`ibm_kingston`)** | **100Q Real S&P-500: `QAOA p=1` vs. `CVaR-BF-DCQO` (`K=35`, `XY4` DD + Twirling)** | `dcl3fscs3rfc73bd3880` (`QAOA`) · `dcl3g7m3bgfs73dr75ig`..`dcl3gocs3rfc73bd395g` (`4` iters) | 4,096 × 5 jobs | `QAOA`: **332 / 61** · `CVaR`: **300 / 43–44** *(0 SWAPs)* | **`CVaR`: `8.74%` exact-$K$ (`101.2×` vs random) vs. `QAOA` `0.024%` (`0.28×`); raw `CVaR-10%` `-76.1%` (`11.71 → 2.80`)** | **`-0.0037`** *(Sharpe `2.04` vs `QAOA` `+0.400`, Random `+0.558`)* | `3.60` best | [`frontier_sp500_100q_156q_ibm_kingston_hardware_20261222T084605Z.json`](experiments/results/qpu_runs/frontier_sp500_100q_156q_ibm_kingston_hardware_20261222T084605Z.json) |
| **IBM Heron r2 (`ibm_kingston`)** | **Full-Chip 156Q Real S&P-500 (`N=156, K=50`, 100% of chip, `XY4` DD + Twirling)** | `dcl3gspkg2os73en6ejg`..`dcl3hd63bgfs73dr778g` (`4` iters) | 4,096 × 4 iters | **500 / 43–49** *(0 SWAPs across 156Q!)* | **Iter 0 → 3: exact-$K$ `0.0% → 3.76%` (`16,026×` vs random); raw `CVaR-10%` `-80.9%` (`55.98 → 10.68`); flips `-68.1%`** | **`4.646`** *(Sharpe `1.97` vs Random `5.380`; HiGHS/SA `3.345`)* | `6.84` mean | [`frontier_sp500_100q_156q_ibm_kingston_hardware_20261222T084605Z.json`](experiments/results/qpu_runs/frontier_sp500_100q_156q_ibm_kingston_hardware_20261222T084605Z.json) |
| **IBM Heron r2 (`ibm_kingston`)** | **12Q Live `Multistage PCE` Solving All `156` Real S&P-500 Stocks (`13.0×` Compression)** | `dcl3r8cs3rfc73bd3sug` (`Raw`) · `dcl3rcks3rfc73bd3t70` (`XY4 DD+Twirl`) | 8,192 × 3 bases (`Z/X/Y`) | **33 / 42** *(1 hexagon plaquette, 0 SWAPs!)* | **Correlator Pearson `r = 0.9958` (`98.72%` sign match across all 156 2-body Paulis); `-10.4%` vs Random using `13×` fewer qubits & `15×` fewer `cz` than 156Q!** | **`4.821`** *(Sharpe `1.80`; 25-swap polish `3.345` = exact HiGHS!)* | `8` sign flips | [`live_12q_pce_156assets_ibm_kingston_hardware_20261222T090713Z.json`](experiments/results/qpu_runs/live_12q_pce_156assets_ibm_kingston_hardware_20261222T090713Z.json) |
| **IBM Heron r2 (`ibm_kingston`)** | **Live Silicon Error-Mitigation Ablation (`20Q` `EstimatorV2` + `50Q` `SamplerV2`)** | `dcl3r8sf4m3s73ch261g`..`dcl3s31kg2os73en73tg` (`20Q`) · `dcl3s763bgfs73dr7skg`..`dcl3schkg2os73en74b0` (`50Q`) | 4,096 × 7 jobs | `20Q`: **76 / 48** · `50Q`: **142 / 41** *(0 SWAPs)* | **`20Q` `ZNE [1,3,5]+TREX+DD` cut exact energy error `-47.6%` (`0.0261 → 0.0137` vs Statevector `-0.4572`); `50Q` `XY4 DD` alone boosted exact-$K$ `+47%` (`1.98% → 2.91%`) & cut raw `CVaR-10%` `-18.3%` in `10.8s`** | `50Q` best: **`-1.522`** (`DD+Twirl` tail) | `0` SWAPs | [`live_mitigation_ablation_ibm_kingston_hardware_20261222T091307Z.json`](experiments/results/qpu_runs/live_mitigation_ablation_ibm_kingston_hardware_20261222T091307Z.json) |

> [!IMPORTANT]
> **Live Hardware Findings (`ibm_kingston` Full-Chip 156Q / 100Q S&P-500 & `ibm_fez` 10Q):** All four superconducting backends executed native/Paulihedral-compiled circuits on live hardware (`ExecutionMode.HARDWARE`, `is_fallback=false`) with single-register measurement and big-endian bitstring decoding.
> - **Full-Covariance `CVaR-BF-DCQO` on Real S&P-500 Equities (`100Q` & Full-Chip `156Q` `ibm_kingston`, `0.188%` median 2Q error, `XY4` DD + Pauli Twirling):** Ranking unmodified raw hardware shots on the full dense $N \times N$ empirical S&P-500 covariance + real 3-body downward co-crash coskewness triads and feeding only the top-10% `CVaR` elite marginals back into 1-body bias fields (`0` extra 2Q gates, `0` SWAPs) produced monotonic live-silicon convergence across every iteration: at **100Q**, `CVaR-BF-DCQO` hit **`8.74%` raw exact-$K$ (`101.2×` random)** vs. **`0.024%` (`0.28×`)** for matched-depth live `100Q QAOA p=1`, beat both `QAOA` (`+0.400`) and Uniform Random (`+0.558`) with **`-0.0037` (`Sharpe 2.04`)**, and cut repaired mean `-26.7%` vs. `QAOA` (`3.509 → 2.572`). On **all `156 / 156` physical qubits**, `CVaR-BF-DCQO` reached **`16,026×` exact-$K$ enrichment** (`3.76%` vs `0.000235%` random), dropped raw `CVaR-10%` **`-80.9%`** (`55.98 → 10.68`), and cut repair Hamming flips **`-68.1%`** (`21.43 → 6.84`). Honestly scored on the full dense covariance, classical `HiGHS`/`SA` (`-0.415` at 100Q, `3.345` at 156Q) still lead on final objective.
> - **12-Qubit Live Silicon `Multistage PCE` (`13.0×` Compression) & `20Q/50Q` Live Error-Mitigation Ladder (`ibm_kingston`):** Compressing all `156` S&P-500 stocks (full dense `156×156` covariance + `69` triads) onto **one native 12-qubit heavy-hex hexagon** (`33 cz`, depth `42`, `0` SWAPs, 3 commuting `Z/X/Y` bases) achieved live-hardware correlator Pearson **`r = 0.9958`** (`98.72%` sign agreement) and **`4.821`** repaired objective (`-10.4%` vs Random `5.380`, within `3.7%` of full-chip `156Q` `4.646` using `13×` fewer qubits and `15×` fewer `cz` gates!). On live `20Q` `EstimatorV2` against exact Statevector `<H>_ideal = -0.4572`, Pauli twirling alone (`L0`) increased bias `+38.7%` by converting coherent errors into depolarizing shrinkage, `TREX` (`L1`) recovered readout loss, and **`ZNE [1,3,5]` (`L2`) slashed exact energy error by `-47.6%`** (`0.0261 → 0.0137`). On `50Q` `SamplerV2`, `XY4` DD alone gave a near-zero-overhead `+47%` exact-$K$ boost (`1.98% → 2.91%`, `-18.3%` raw `CVaR-10%` in `10.8s`).
> - **10-Qubit `ibm_fez` Coupled HUBO (`median_2q_error = 0.00268`):** Only `26 / 1,024` (`2.54%`) states are feasible, yet hardware sampled `108 / 1,024` (`10.55%`) raw feasible shots (`4.15×` enrichment across `25 / 26` distinct feasible states). Because an infeasible state (`"0101011010"`, $E_{\text{Ising}} = 3.091$) sat lower in unbalanced Ising penalty energy than the true feasible optimum ($E_{\text{Ising}} = 6.041$), deterministic validator-filtered post-selection cut operational cost by **`-37.0%`** vs. blind $\arg\min(E_{\text{Ising}})$ + MILP repair (`10.107 -> 6.367`).

<p align="center">
  <img src="docs/assets/fig13_ibm_kingston_live_mitigation_and_12q_pce.png" alt="Live ibm_kingston 20Q EstimatorV2 ZNE/TREX error mitigation ladder (-47.6% error) with 50Q XY4 DD inset, and 12Q Multistage PCE (13x compression, r=0.9958) vs Full-Chip 156Q on the exact same 156 real S&P-500 stocks" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/fig12_ibm_kingston_sp500_100q_156q_cvar_vs_qaoa.png" alt="Live 100Q and Full-Chip 156Q ibm_kingston Real S&P-500 CVaR-BF-DCQO monotonic convergence and head-to-head comparison vs live 100Q QAOA p=1, Uniform Random, and Classical HiGHS/SA" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/fig11_ibm_100q_portfolio_utility.png" alt="Live 100-qubit ibm_kingston 2-iteration Bias-Field portfolio convergence and honest full-covariance comparison vs 100Q Tesla T4 MPS, Simulated Annealing, and HiGHS MILP" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/fig8_ibm_fez_10q_enrichment_and_postselection.png" alt="Live 10-qubit ibm_fez 4.15x feasibility enrichment and -37.0% operational cost win from validator post-selection vs blind Ising argmin" width="96%" />
</p>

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
| **100Q Sparse Heavy-Hex MPS** | **$N = 100, \chi \in \{16, 32, 64\}$ (`2,048` shots)** | — *(2¹⁰⁰ SV impossible)* | **`18.01 s` / `33.45 s` / `71.29 s`** | RCM bandwidth `79 → 9` (`8.78×`), `29.5 MiB` VRAM, repaired best **`2.430`** (`χ=64`) | [`tyrone_100q_mps_portfolio.json`](experiments/results/tyrone_runs_batch2/tyrone_100q_mps_portfolio.json) |
| **5-Seed Multi-Scale Ablation** | `48V/6Q` (100 total runs) | — | — | **Adjoint `L-BFGS-B` PCE #1 (`67.720`)** vs. greedy (`68.030`), SA (`69.969`), random (`77.312`); `100%` repaired feasibility | [`summary.json`](experiments/results/tyrone_runs_batch2/summary.json) |
| **Hardware-Calibrated ZNE** | $p_{2Q} \in [0.001, 0.005]$ (24 runs) | — | — | **`73.1%`** bias cut at $p_{2Q}=0.001$ (`19.540 -> 17.701` vs. ideal `17.023`); `52.2%` at $p_{2Q}=0.005$ | [`summary.json`](experiments/results/tyrone_runs/summary.json) |

<p align="center">
  <img src="docs/assets/fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.png" alt="Dense-MPS N=16 crossover to chi=192, on-device BF-DCQO scaling to N=27 on Tesla T4, and cross-vendor IBM ibm_marrakesh vs IQM Garnet 6Q shot distributions" width="98%" />
</p>

---

## Python SDK & CLI Reference

### 1. 5-Line Domain-Agnostic Python SDK (Portfolio HUBO with 3-Body Sector Triads)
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

### 2. Tested CLI Commands (`pravaha-q`)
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

<details>
<summary><strong>Optional: Zero-Shot Dry-Run for Live IBM Heron &amp; IQM Garnet Hardware Harnesses</strong></summary>

Both hardware scripts default strictly to **`0`-shot `--dry-run`** (transpilation, ISA verification, and credential redaction without touching live queues). Submitting real QPU jobs requires passing `--submit --confirm-live-qpu` explicitly:

```bash
# IBM Quantum Runtime dry-run (0 shots spent)
python experiments/run_ibm_qpu_smoke.py --dry-run

# IQM Resonance Garnet dry-run (0 shots spent; install iqm-client[qiskit] in a separate venv)
python experiments/run_iqm_qpu_smoke.py --dry-run
```

</details>

---

## Honest Limitations & Negative Results

> [!NOTE]
> To keep this repository scientifically grounded for quantum computing researchers, we explicitly document where classical baselines or hardware noise currently limit performance.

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

## Verification & Quality Gates

| Gate | Status | Verified Scope |
| :--- | :---: | :--- |
| **Python Test Suite (`pytest -q`)** | **PASS (`111/111`)** | Unit, integration, cross-SDK parity (Qiskit v2 / PennyLane / Cirq), property invariants, 100Q portfolio/MPS utility suite, CLI UX, API CORS, and live-JSON paper sync (`0` COBYLA warnings) |
| **GitHub Actions CI** | **GREEN** | [`ci-verification-matrix.yml`](.github/workflows/ci-verification-matrix.yml), [`benchmark-regression-guard.yml`](.github/workflows/benchmark-regression-guard.yml), and [`latex-paper-compiler.yml`](.github/workflows/latex-paper-compiler.yml) |
| **Paper & Figures Integrity** | **PASS** | All 10 figures generated deterministically from committed JSONs under `experiments/results/` (`0` hardcoded synthetic arrays; escaped LaTeX tables) |
| **Frontend Build & Typecheck** | **PASS** | `npx tsc --noEmit && npm run build` (`0` TypeScript errors, deployed live on Vercel) |
| **Responsive Pixel-Geometry QA** | **PASS (`9.18/10`)** | Inspected live at `1440×900` (desktop) and `390×844` (mobile) — `0` console/page errors, `0` failed requests, `0px` horizontal overflow, `>= 44px` mobile tap targets |

---

## Full-Stack Control Plane & REST API

```bash
# Start FastAPI backend on http://localhost:8000 (explicit CORS allowlist, allow_credentials=False)
uvicorn api.main:app --reload --port 8000

# In a second terminal, start the React/TypeScript frontend on http://localhost:5173
cd frontend && npm install && npm run dev
```

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /api/v1/health` | Liveness & readiness probe (`version`, `compiler`, `jobs_executed`) |
| `GET /api/v1/metrics` | Prometheus text telemetry scrape endpoint |
| `POST /api/v1/topology/generate` | Synthesize coupled Edge-AI + 3-Phase Microgrid digital twin |
| `POST /api/v1/compiler/inspect` | Compile 3-Body HUBO → Ising Spin Glass + Paulihedral OpenQASM 3.0 / CUDA-Q IR |
| `POST /api/v1/optimize/run` | Run `bf_dcqo`, `pce`, `iqo_bnb`, or `mps` with deterministic MILP feasibility repair |
| `POST /api/v1/benchmarks/landscape` | Compute 2D $(\gamma, \beta)$ energy landscape tomography |
| `POST /api/v1/benchmarks/compare-sdks` | Cross-SDK parity across Qiskit v2, PennyLane, Cirq, MPS, and exact spectral reference |

---

## Repository Structure & Documentation Map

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
├── frontend/            # React/TypeScript showcase & Verified Hardware Proof UI (Vercel)
├── paper/               # LaTeX manuscript (main.tex) + 10-figure deterministic builder
├── experiments/         # Tyrone GPU suite, IBM & IQM QPU smoke CLIs, committed JSON results
├── notebooks/           # 12 executable quick-demo Jupyter notebooks
├── docs/                # Specifications, 6 ADRs, 3 RFCs, and empirical PNG assets
├── tests/               # 111 unit, integration, cross-SDK, and property tests
├── DESIGN.md            # Locked UI/UX design tokens, layout budgets, and QA criteria
└── AGENTS.md            # Engineering invariants, compute tiers, and verification gates
```

| Documentation | Purpose |
| :--- | :--- |
| [`docs/00_NON_TECHNICAL_EXECUTIVE_PRIMER.md`](docs/00_NON_TECHNICAL_EXECUTIVE_PRIMER.md) | Plain-English executive overview of why hybrid constraint optimization matters |
| [`docs/01_VISUAL_MATH_WALKTHROUGH.md`](docs/01_VISUAL_MATH_WALKTHROUGH.md) | Step-by-step worked 3-qubit HUBO → Ising → AGP derivation |
| [`docs/02_SYSTEM_ARCHITECTURE_AND_FLOWCHARTS.md`](docs/02_SYSTEM_ARCHITECTURE_AND_FLOWCHARTS.md) | System architecture, module boundaries, and control-plane flowcharts |
| [`docs/03_MATHEMATICAL_SPECIFICATION.md`](docs/03_MATHEMATICAL_SPECIFICATION.md) | Full mathematical specification for 3-body HUBO, unbalanced penalties, PCE, and MILP repair |
| [`docs/04_COMPILER_TRANSPILER_AND_HARDWARE_GUIDE.md`](docs/04_COMPILER_TRANSPILER_AND_HARDWARE_GUIDE.md) | Paulihedral cancellation, Heavy-Hex/Grid routing, OpenQASM 3.0 & CUDA-Q guide |
| [`docs/05_DEPLOYMENT_AND_OPERATIONS_MANUAL.md`](docs/05_DEPLOYMENT_AND_OPERATIONS_MANUAL.md) | Local deployment, FastAPI operations, and hardware credential hygiene |
| [`DESIGN.md`](DESIGN.md) · [`AGENTS.md`](AGENTS.md) | Showcase visual system contract, engineering laws, and GPU/QPU compute tiers |

---

## Executable Quick-Demo Notebooks

### Core Mathematical & Algorithmic Deep-Dives

| # | Notebook | Focus |
| :-: | :--- | :--- |
| 01 | [`01_Intuition_to_HUBO_and_Ising_Physics.ipynb`](notebooks/01_Intuition_to_HUBO_and_Ising_Physics.ipynb) | Derivation from scheduling to 3-local Ising Spin Glasses and unbalanced penalties |
| 02 | [`02_BF_DCQO_Zero_Variational_Loop_Engine.ipynb`](notebooks/02_BF_DCQO_Zero_Variational_Loop_Engine.ipynb) | Analytical Adiabatic Gauge Potentials and longitudinal bias-field updates |
| 03 | [`03_Pauli_Correlation_Encoding_100Vars_8Qubits.ipynb`](notebooks/03_Pauli_Correlation_Encoding_100Vars_8Qubits.ipynb) | Sub-linear compression of 84 binary variables onto 7 qubits |
| 04 | [`04_IQO_Backtracking_Branch_and_Bound_and_MPS.ipynb`](notebooks/04_IQO_Backtracking_Branch_and_Bound_and_MPS.ipynb) | Correlation rounding, backtracking trees, and MPS tensor networks |
| 05 | [`05_Multi_SDK_Cross_Verification_and_Compiler.ipynb`](notebooks/05_Multi_SDK_Cross_Verification_and_Compiler.ipynb) | Cross-SDK parity across Qiskit v2, PennyLane, and Cirq, plus OpenQASM 3.0 & CUDA-Q export |
| 06 | [`06_Hardware_Noise_ZNE_TREX_and_CVaR_Lab.ipynb`](notebooks/06_Hardware_Noise_ZNE_TREX_and_CVaR_Lab.ipynb) | Noise resilience with ZNE, TREX readout mitigation, and $\text{CVaR}_\alpha$ |

### Domain Mini-Projects

| # | Notebook | Domain Problem |
| :-: | :--- | :--- |
| 07 | [`07_MiniProject_LLM_Cluster_Token_Router.ipynb`](notebooks/07_MiniProject_LLM_Cluster_Token_Router.ipynb) | Distributed LLM prefill/decode routing and KV-cache transfers |
| 08 | [`08_MiniProject_Solar_Battery_Microgrid_Arbitrage.ipynb`](notebooks/08_MiniProject_Solar_Battery_Microgrid_Arbitrage.ipynb) | 24-hour solar + BESS microgrid dispatch under time-of-use pricing |
| 09 | [`09_MiniProject_EV_Fleet_V2G_Transformer_Guard.ipynb`](notebooks/09_MiniProject_EV_Fleet_V2G_Transformer_Guard.ipynb) | Coordinating 48 EV chargers on 6 qubits via PCE |
| 10 | [`10_MiniProject_Satellite_Constellation_Downlink.ipynb`](notebooks/10_MiniProject_Satellite_Constellation_Downlink.ipynb) | LEO CubeSat downlink and solar budget scheduling on Cirq |
| 11 | [`11_MiniProject_Chiplet_Thermal_Floorplanning.ipynb`](notebooks/11_MiniProject_Chiplet_Thermal_Floorplanning.ipynb) | 3D IC chiplet thermal throttling via 3-body cubic HUBO couplings |
| 12 | [`12_MiniProject_Disaster_Relief_Drone_Swarm.ipynb`](notebooks/12_MiniProject_Disaster_Relief_Drone_Swarm.ipynb) | Multi-drone medical delivery routing using IQO-BnB |

---

## References & Citation

1. **Cadavid, A. G., et al. (2025).** *Bias-field digitized counterdiabatic quantum optimization.* Physical Review Research, 7(2), L022010.
2. **Romero, S. V., et al. (2025).** *Bias-Field Digitized Counterdiabatic Quantum Algorithm for Higher-Order Binary Optimization.* Kipu Quantum / arXiv:2409.04477.
3. **Usuki, R., Arai, D., Okada, K. N., & Fujii, K. (2026).** *Enhancing Pauli Correlation Encoding for quantum optimization via systematic expressivity analysis.* arXiv:2609.09718.
4. **Sciorilli, M., et al. (2025).** *Towards large-scale quantum optimization solvers with few qubits.* Nature Communications, 16, 476.
5. **Montañez-Barrera, J. A., Willsch, D., & Michielsen, K. (2024).** *Unbalanced penalization: A new approach to encode inequality constraints of combinatorial problems for quantum optimization algorithms.* Quantum Science and Technology, 9(2), 025022.
6. **Egger, D. J., Mareček, J., & Woerner, S. (2021).** *Warm-starting quantum optimization.* Quantum, 5, 479.
7. **Chandarana, P., et al. (2022).** *Digitized-counterdiabatic quantum approximate optimization algorithm.* Physical Review Research, 4(1), 013141.
8. **Barkoutsos, P. K., et al. (2020).** *Improving Variational Quantum Optimization using CVaR.* Quantum, 4, 256.

<details>
<summary><strong>Cite PravahaQ (BibTeX)</strong></summary>

```bibtex
@software{kumar2026pravahaq,
  author       = {Pushkar Kumar},
  title        = {PravahaQ: Domain-Agnostic 3-Body HUBO, BF-DCQO, Multistage PCE, and GPU MPS Quantum Optimization Engine},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/Pushkar0997/PravahaQ},
  license      = {Apache-2.0}
}
```

</details>

---

Authored and maintained by **Pushkar Kumar** (Department of CSE, AI & Quantum Technologies, MIT ADT University, Pune). Licensed under [Apache 2.0](LICENSE).
