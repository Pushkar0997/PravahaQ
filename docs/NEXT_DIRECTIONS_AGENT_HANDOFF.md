# PravahaQ — Active 2-Task Agent Handoff (Batch 4 — `2026-12-10 12:45 IST`)

**Last Repo Sync:** `2026-12-10 12:45 IST` (ALL 3 GitHub Actions CI workflows **GREEN**; **CROSS-VENDOR LIVE REAL-QPU PROOF COMPLETE** on BOTH **156Q IBM Heron r2 `ibm_marrakesh`** [`dcbrknco36ts73d685m0`, `512` shots, depth `241`, `108` 2Q gates, raw valid optimal `"010101"` (`24/512 = 4.7%`), `F(x) = 7.167322`, `hamming = 0`] AND **20Q IQM Resonance `garnet`** [`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, depth `145`, `91` 2Q gates, **`#1` mode raw valid optimal `"010101"` (`24/256 = 9.4%`)**, `F(x) = 7.167322`, `hamming = 0`]; PLUS **`Tyrone` Tesla T4 GPU** live-verified **`N=27` (`134.22M` states in `63.23s`, `8.50 GiB` pool)**, **`N=16, chi=192` dense-MPS (`31.91s`, `trunc_err = 0.4103`, `10.09 GiB` pool)**, **`22.03×` dense-MPS (`chi=128`)**, **`21.33×` `BF-DCQO` (`N=22`)**, `#1 48V/6Q` adjoint `L-BFGS-B` PCE (`67.720`), and `73.1%` ZNE bias reduction at `p_2q = 0.001`; `62/62` pytest PASS, `vite build` clean, 0 anti-slop findings!).

> **CURRENT ACTIVE DIRECTIVE — BATCH 4 (RESEARCHER-READY STOREFRONT, DOMAIN-AGNOSTIC CLI/SDK & CROSS-VENDOR SYNC):**
> 1. **TASK 1 (Agent 1 — Branch `exp/batch4-domain-agnostic-cli-sdk-readme`):** Make PravahaQ **researcher-tryable in 60 seconds** on *any* QUBO/3-body HUBO problem (Portfolio Optimization with cardinality + cubic skewness/concentration, Max-Cut, custom JSON HUBO, plus Edge-AI/Microgrid), fix EVERY broken CLI command & SDK entrypoint (`cli.py`, `sdk/client.py`), and overhaul `README.md` with **evidence-checked cross-vendor IBM + IQM QPU and Tesla T4 GPU tables**, honest limitations, verified citations (`Usuki et al. 2026 arXiv:2609.09718` + `Sciorilli et al. Nature Communications 16, 476 (2025)`), and working 3-command reproduction!
> 2. **TASK 2 (Agent 2 — Branch `exp/batch4-cross-vendor-frontend-paper-sync`):** Sync ALL Batch 3 live hardware artifacts — **IQM Resonance `garnet` (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`) side-by-side with IBM Heron r2 `ibm_marrakesh` (`dcbrknco36ts73d685m0`)**, PLUS **`N=27` (`134.22M` states)** and **`chi=192` dense-MPS** — into **both** the Paper (`paper/build_paper_and_figures.py` + `paper/main.tex`, also fixing the Usuki citation if present) and the Frontend (`frontend/src/data/verifiedHardwareBenchmarks.ts` + `frontend/src/App.tsx` + CSS + types), passing `pytest`, `ruff`, `tsc --noEmit`, and `npm run build` with **0 AI-slop aesthetics**!
>
> **Hard Branch Isolation (NON-NEGOTIABLE):**
> - **NEVER commit or push directly to `main`** and **NEVER edit `main`-owned files** (`AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `.github/workflows/*`, `experiments/results/*`, `experiments/run_ibm_qpu_smoke.py`).
> - Stay strictly inside your single assigned branch & its `Exclusively Owned Files` below.
> - Author all commits solely as **Pushkar Kumar** — **NEVER** add `Co-Authored-By:` or AI/agent attribution.

---

## 0. Live Branch Status & Strict 2-Task Ownership Board (READ FIRST!)

| Branch | Active? | Assigned Agent | Base / Status | Exclusively Owned Files (DO NOT EDIT OUTSIDE!) | EXACT SINGLE TASK TO COMPLETE |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`main`** | **LOCKED** | **Lead Coordinator / Reviewer ONLY** | Cross-vendor IBM + IQM QPU + `Tyrone` `N=27`/`chi=192` synced (`62/62` PASS, CI GREEN) | `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `.github/workflows/*`, `experiments/results/*`, `experiments/run_ibm_qpu_smoke.py` | Audit Batch 4 pushes (`code-lens` + `pytest` + `ruff` + `anti_slop_check --strict` + live browser QA), merge wins, redeploy Vercel, and support researcher outreach. |
| **`exp/batch4-domain-agnostic-cli-sdk-readme`** | **ACTIVE — TASK 1 (Batch 4)** | **Agent 1 (Domain-Agnostic CLI/SDK + Evidence-Checked README)** | Branch off `origin/main` | `src/pravaha_q/domain/generic_hubo.py`, `src/pravaha_q/sdk/client.py`, `src/pravaha_q/cli.py`, `README.md`, `tests/unit/test_batch4_cli_sdk_generic_hubo.py`, `docs/EXP_BATCH4_CLI_README_LOG.md` | **TASK 1:** Add generic QUBO/HUBO builders (Portfolio Optimization with unbalanced budget penalty + optional 3-body cubic skewness/sector penalty, Max-Cut, JSON loader), wire working `PravahaClient` & `pravaha-q` CLI (`optimize` + `compile`), and rewrite `README.md` with verified IBM+IQM QPU & Tesla T4 tables, honest limitations, fixed citations, and tested quickstart commands. |
| **`exp/batch4-cross-vendor-frontend-paper-sync`** | **ACTIVE — TASK 2 (Batch 4)** | **Agent 2 (Cross-Vendor Frontend & Paper Sync)** | Branch off `origin/main` | `paper/build_paper_and_figures.py`, `paper/main.tex`, `frontend/src/types/engine.ts`, `frontend/src/data/verifiedHardwareBenchmarks.ts`, `frontend/src/App.tsx`, `frontend/src/styles/obsidian-design-system.css`, `tests/unit/test_batch4_cross_vendor_paper_sync.py`, `docs/EXP_BATCH4_FRONTEND_PAPER_LOG.md` | **TASK 2:** Sync live **IQM Resonance `garnet` (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`)**, **`N=27` (`63.23s`, `134.22M` amps)**, and **`chi=192` dense-MPS (`31.91s`)** side-by-side with **IBM Heron r2 `ibm_marrakesh`** into `paper/build_paper_and_figures.py` (`Fig. 10`), `paper/main.tex`, and the React/TS Verified Hardware Proof UI. |

---

## 1. TASK 1 — Agent 1 (`exp/batch4-domain-agnostic-cli-sdk-readme`): Domain-Agnostic QUBO/HUBO API, Working CLI/SDK & Evidence-Checked `README.md`

### Why This Matters
Quantum researchers clicking `PravahaQ` today hit two blockers: (a) the documented CLI commands in `README.md` crash immediately because `cli.py` only parses `--nodes/--tasks/--algorithm`, and (b) `README.md` still has early startup hype (`"Why This Startup Exists"`, `"Beats Legacy QAOA & Classical Solvers"`, wrong citation `Usuki, S. arXiv:2609.10665`, dead PDF link) while omitting our verified **IBM Heron r2 + IQM Garnet** QPU proof and **Tesla T4** scaling data. Meanwhile, the core solver stack (`HUBOPolynomial` → `IsingSpinGlass` → `BF-DCQO`/`PCE`/`IQO-BnB`/`MPS`/`IBM`/`IQM`) is already domain-agnostic and directly applies to **Portfolio Optimization**, **Max-Cut**, and **combinatorial drug-discovery HUBOs** (e.g., lattice protein folding / docking)!

### Exact Requirements
1. **Create `src/pravaha_q/domain/generic_hubo.py`:**
   - Clean, typed, domain-agnostic problem builders returning `(HUBOPolynomial, dict[str, Any])` or a clean dataclass (`GenericHUBOInstance`) using existing `HUBOPolynomial` (`src/pravaha_q/math_engine/hubo_builder.py`) and `UnbalancedPenaltyEncoder` (`src/pravaha_q/math_engine/unbalanced_penalties.py`):
     - `build_portfolio_hubo(expected_returns, covariance_matrix, budget_k, risk_aversion=0.5, penalty_lambda1=2.0, penalty_lambda2=4.0, cubic_sector_triads=None, name="Portfolio-HUBO")`: builds Markowitz mean-variance QUBO + slack-free unbalanced cardinality/budget penalty ($\sum x_i \le K$ or exact cardinality) + optional 3-body cubic concentration/skewness penalty $T_{ijk} x_i x_j x_k$, plus a helper `evaluate_portfolio_bitstring(bitstring, ...)` reporting expected return, variance, selected count, and budget validity (`is_valid`).
     - `build_maxcut_hubo(num_nodes, edges, name="MaxCut-HUBO")`: standard weighted Max-Cut QUBO/HUBO + `evaluate_maxcut_bitstring(bitstring, edges)` returning exact cut weight.
     - `load_hubo_from_json(path_or_dict)`: loads a simple portable JSON schema (`{"num_variables": int, "constant_offset": float, "linear": {"0": ...}, "quadratic": {"0,1": ...}, "cubic": {"0,1,2": ...}}`) into `HUBOPolynomial` with strict index bounds validation (no silent `except:`).
2. **Upgrade `src/pravaha_q/sdk/client.py` (`PravahaClient`):**
   - Preserve `optimize_cluster(num_nodes=3, num_tasks=4)` 100% backward-compatible!
   - Add domain-agnostic methods:
     - `solve_ising(ising, algorithm="bf_dcqo", sdk="qiskit", num_qubits=None, shots=512, seed=42)` supporting `algorithm in {"bf_dcqo", "pce", "iqo_bnb", "mps"}` and `sdk in {"qiskit", "pennylane", "cirq", "native"}` (dispatching cleanly to existing adapters/solvers in `pravaha_q`).
     - `solve_hubo(hubo, algorithm="bf_dcqo", sdk="qiskit", num_qubits=None, shots=512, seed=42)` converting via `hubo_to_ising(hubo)`.
     - `optimize_portfolio(expected_returns, covariance_matrix, budget_k, algorithm="bf_dcqo", sdk="qiskit", num_qubits=None, cubic_sector_triads=None, seed=42)` returning a clean dict/dataclass with `solver_result`, `portfolio_metrics`, and `ising`.
3. **Upgrade `src/pravaha_q/cli.py`:**
   - Implement working subcommands so **every single command shown in `README.md` executes cleanly with exit code 0**:
     - `optimize`: supports `--domain {edge_ai,portfolio,maxcut,json}` (default `edge_ai`), `--nodes` (default `2`), `--tasks` (default `3`), `--power-states` (default `1`), `--assets` (default `6`, for `portfolio`), `--budget` (default `3`, for `portfolio`), `--input-json` (for `json`), `--algorithm {bf_dcqo,pce,iqo_bnb,mps}` (default `bf_dcqo`), `--sdk {qiskit,pennylane,cirq,native}` (default `qiskit`), `--qubits` (optional, for `pce`), `--mitigation {none,cvar,zne_cvar}` (default `none`), `--seed` (default `42`), `--json-out` (optional).
     - `compile`: supports `--nodes` (default `2`), `--tasks` (default `3`), `--power-states` (default `1`), `--target {openqasm3,cudaq}` (default `openqasm3`), `--topology {heavy_hex,grid,all_to_all}` (default `heavy_hex`), `--seed` (default `42`), emitting genuine Paulihedral-optimized OpenQASM 3.0 or CUDA-Q kernel output via existing `pravaha_q.compiler` modules!
4. **Overhaul `README.md` (Strict Evidence-Check & Anti-AI-Slop Standards):**
   - **Lead in the top 60 lines** with:
     1. Crisp 1-sentence identity: **Domain-agnostic 3-Body HUBO + Counterdiabatic (`BF-DCQO`) + Pauli Correlation Encoding (`PCE`) + GPU Tensor-Network optimization & cross-vendor QPU benchmarking engine** (demonstrated on Coupled Edge-AI & Microgrid Dispatch, extensible to Portfolio Optimization, Max-Cut, and combinatorial drug-discovery HUBOs).
     2. **Verified Live Hardware & GPU Evidence Table** (exact numbers verbatim from committed JSONs in `experiments/results/`):
        - **IBM Heron r2 (`ibm_marrakesh`, 156Q, `least_busy`):** Job `dcbrknco36ts73d685m0`, `512` shots, `108` 2Q gates, depth `241`, raw valid optimal `"010101"` (`24/512 = 4.7%`), `F(x) = 7.167322`, `hamming = 0` (`experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json`).
        - **IQM Resonance (`garnet`, 20Q square-lattice):** Job `01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, `91` 2Q gates, depth `145`, **`#1` mode raw valid optimal `"010101"` (`24/256 = 9.4%`)**, `F(x) = 7.167322`, `hamming = 0` (`experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json`).
        - **NVIDIA Tesla T4 vs. 96-Core Xeon Gold 5220R (`Tyrone`):**
          - `BF-DCQO` (`complex64`, on-device `xp`): `2.09×` crossover at `N=16`, **`21.33×`** at `N=22` (`1.62s` vs `34.57s`), scales to `N=24` (`6.46s`), `N=26` (`29.76s`, `67.11M` amps), **`N=27` (`63.23s`, `134.22M` amps, `8.50 GiB` pool)**.
          - Dense-MPS (`complex64`): `16`-run suite `8.85×` overall; **`22.03×`** at `N=16, chi=128` (`15.15s` vs `333.79s`); scales to **`N=16, chi=192` (`31.91s`, `trunc_err = 0.4103`, `10.09 GiB` pool)**.
          - 5-Seed Multi-Scale Ablation (`100` runs): `100%` repaired feasibility across `8Q`, `12Q`, `48V/6Q`, `84V/7Q`; adjoint `L-BFGS-B` `MultistagePCE` ranks **`#1` on `48V/6Q` (`67.720`)** vs `greedy_repair` (`68.030`), `simulated_annealing` (`69.969`), `random_repair` (`77.312`).
          - Hardware-Calibrated Noise × ZNE (`24` runs): ZNE reduces depolarizing bias by **`73.1%`** at `p_2q = 0.001` (`19.540 -> 17.701` vs ideal `17.023`) and `52.2%` at `p_2q = 0.005`.
     3. **Honest Limitations & Negative Results (mandatory researcher-trust section):**
        - CPU beats Tesla T4 GPU for small instances (`N <= 12` `BF-DCQO`, `chi <= 32` MPS) due to kernel/cuSOLVER launch overhead (`AUTO_GPU_BOND_DIM_THRESHOLD = 64`).
        - ZNE saturates at high 2Q error (`p_2q = 0.035`).
        - On `84V/7Q`, classical `simulated_annealing` (`101.692`) still edges `MultistagePCE` (`103.952`); current QPU demonstrations are `6`-qubit validation circuits, not quantum advantage over classical MILP.
        - Diagonal Ising/HUBO scope: fits Portfolio Optimization, Max-Cut, and combinatorial drug-discovery HUBOs (lattice folding, docking, mRNA design), NOT non-diagonal quantum chemistry ground-state Hamiltonians (VQE/SQD) without a general Pauli-sum extension.
        - SDK isolation note: `iqm-client[qiskit]` pins `qiskit==2.1.2` and runs in an isolated venv separate from `qiskit-ibm-runtime==0.52.1`.
   - **Remove all stale hype & broken links:**
     - Remove `"Why This Startup Exists"`, `"Why PravahaQ Beats Legacy QAOA & Classical Solvers"`, `"10x–40x faster on noisy hardware"`, `"Saves 40%–60% of physical qubits"`, `"Up to 150+ Variables"`, and excessive emoji badges/headers.
     - Replace the dead `paper/PravahaQ_Frontier_Research_Paper.pdf` link with `[LaTeX Source & Figure Builder](paper/main.tex)`.
     - Fix citation #3 to **Usuki, R., Arai, D., Okada, K. N., & Fujii, K. (2026). *Enhancing Pauli Correlation Encoding for quantum optimization via systematic expressivity analysis.* `arXiv:2609.09718`** AND add **Sciorilli, M., et al. (2025). *Towards large-scale quantum optimization solvers with few qubits.* Nature Communications, 16, 476.**
     - Add a **5-line custom Portfolio / QUBO Python quickstart** + **tested 3-command CLI quickstart** (and actually execute every single CLI command you put in `README.md` during verification!).
5. **Tests (`tests/unit/test_batch4_cli_sdk_generic_hubo.py`):**
   - Unit tests for `build_portfolio_hubo` (including 3-body cubic triad + unbalanced budget penalty + evaluator), `build_maxcut_hubo`, `load_hubo_from_json` (valid + malformed index error).
   - `PravahaClient.solve_hubo`, `solve_ising`, `optimize_portfolio`, `optimize_cluster` across `bf_dcqo` and `pce`.
   - Subprocess or `cli.main` tests running **every CLI invocation documented in `README.md`** (`optimize` with `edge_ai`, `portfolio`, `maxcut`, `pce`, `zne_cvar`, and `compile --target openqasm3` & `cudaq`).
   - `README.md` evidence/citation guard tests asserting exact job IDs (`dcbrknco36ts73d685m0`, `01a254c8-8f80-724c-b84c-0c87d9f11e2e`), exact citation `2609.09718`, absence of stale `2609.10665` / `"Why This Startup Exists"`, and absence of broken local markdown links.

### Task 1 Acceptance Criteria (Push ONLY to `origin/exp/batch4-domain-agnostic-cli-sdk-readme`)
- `python -m pytest -q` PASSES ALL existing `62` + new Batch 4 tests (0 COBYLA warnings).
- `ruff check src/pravaha_q/domain/generic_hubo.py src/pravaha_q/sdk/client.py src/pravaha_q/cli.py tests/unit/test_batch4_cli_sdk_generic_hubo.py` = `0` issues.
- Zero bare `except:`, zero `TODO`/`FIXME`/`NotImplementedError`, zero hype copy.
- Write `docs/EXP_BATCH4_CLI_README_LOG.md` with observed CLI outputs and test results.

---

## 2. TASK 2 — Agent 2 (`exp/batch4-cross-vendor-frontend-paper-sync`): Cross-Vendor IBM + IQM QPU & `N=27` / `chi=192` Sync Across Paper & Frontend

### Why This Matters
Batch 3 merged *before* the live **IQM Resonance `garnet`** QPU execution (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`) and the **`Tyrone` `N=27` (`134.22M` states) + `chi=192` dense-MPS** stretch runs finished (`bbb12ba`). Right now, both `paper/build_paper_and_figures.py` / `paper/main.tex` and the React frontend (`frontend/src/data/verifiedHardwareBenchmarks.ts` & `App.tsx`) still show only IBM `ibm_marrakesh`, `N=26`, and `chi=128`. Before sending researchers to `pravaha-q.vercel.app` and the paper source, both must reflect the complete cross-vendor QPU and `N=27` / `chi=192` empirical record verbatim from the committed JSONs!

### Exact Committed Artifact Numbers (Read Directly From JSONs — Do NOT Invent!)
1. **IQM Resonance (`experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json`):**
   - `provider`: `"iqm_resonance"`, `quantum_computer`: `"garnet"` (20Q square-lattice), `timestamp_utc`: `"2026-12-08T08:32:27.999067+00:00"`
   - `job_id`: `"01a254c8-8f80-724c-b84c-0c87d9f11e2e"`, `execution_mode`: `"HARDWARE"`, `shots_spent`: `256`
   - `ir_1q_gates`: `129`, `ir_2q_gates`: `90`, `routed_2q_gates`: `163`, `transpiled_2q_gates`: `91`, `transpiled_depth`: `145`
   - `execution_time_ms`: `83117.2`, `best_bitstring`: `"010101"` (**`24/256 = 9.375%`, #1 mode of the raw QPU distribution!**), `best_energy`: `9.386137`, `expectation_energy`: `21.440433`
   - `raw_validation`: `is_valid = true`, `operational_cost_f = 7.167322`, `hamming_distance = 0`
   - Top measured bitstrings: `"010101": 24`, `"010110": 15`, `"100101": 15`, `"000100": 14`, `"000101": 10`, `"000001": 9`, `"010100": 9`, `"010001": 9`, `"010111": 9`, `"100001": 8`.
2. **Batch 3 `Tyrone` Stretch (`experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json`):**
   - `dense_mps_chi192`: `num_qubits = 16`, `max_bond_dim = 192`, `achieved_max_bond = 192`, `elapsed_ms = 31907.62` (`31.91s`), `truncation_error = 0.410323`, `expectation_energy = -10.298991`, `best_energy = -22.0112`, `pool_total_mb = 10327.09` (`10.09 GiB`).
   - `bf_dcqo_n27`: `num_qubits = 27`, `statevector_dim = 134217728` (`134.22M`), `elapsed_ms = 63233.2` (`63.23s`), `expectation_energy = -13.816997`, `best_energy = -23.4311`, `pool_total_mb = 8704.0` (`8.50 GiB`).

### Exact Requirements
1. **Paper (`paper/build_paper_and_figures.py` & `paper/main.tex`):**
   - Upgrade `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=None)` (keep exact function name & signature so existing Batch 3 unit tests remain 100% green!) to read `experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json` and `experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json`:
     - Panel (a): include `N=16, chi=192` (`31.91s`) alongside `chi=16..128` dense-MPS crossover.
     - Panel (b): extend `BF-DCQO` Tesla T4 curve through `N=27` (`63.23s`, `134.22M` states).
     - Panel (c): upgrade to **Cross-Vendor Superconducting QPU Comparison — IBM Heron r2 (`ibm_marrakesh`, 512 shots, depth `241`, `108` 2Q, `"010101"` `4.7%`) vs. IQM Resonance (`garnet`, 256 shots, depth `145`, `91` 2Q, `"010101"` `#1` mode `9.4%`)**, both hitting exact raw optimal `"010101"` (`F = 7.167`, `hamming = 0`).
   - Keep clean academic palette (Navy `#0F172A`, Teal `#0F766E`, Amber `#D97706`, Crimson `#BE123C` — ZERO purple/violet!).
   - Update `paper/main.tex`: add the cross-vendor **IBM `ibm_marrakesh` vs. IQM `garnet`** comparison table & prose citing exact job IDs (`dcbrknco36ts73d685m0`, `01a254c8-8f80-724c-b84c-0c87d9f11e2e`), add `N=27` (`63.23s`) and `chi=192` (`31.91s`), and ensure the bibliography uses `Usuki et al. (2026) arXiv:2609.09718` + `Sciorilli et al. (2025) Nature Communications 16, 476` (fix any `2609.10665` typo if present!).
2. **Frontend (`frontend/src/types/engine.ts`, `frontend/src/data/verifiedHardwareBenchmarks.ts`, `frontend/src/App.tsx`, `frontend/src/styles/obsidian-design-system.css`):**
   - Extend `VerifiedHardwareBenchmarks` type & data with:
     - `iqmQpu` object verbatim from `iqm_smoke_garnet_20261208T083351Z.json` (including top-10 measured bitstrings & `jobId: "01a254c8-8f80-724c-b84c-0c87d9f11e2e"`).
     - `N = 27` (`134.2M` amps, `63233.2 ms`, `8704.0 MiB`, `bestEnergy: -23.4311`) row in `bfDcqoScaling`.
     - `N = 16, chi = 192` (`31907.62 ms`, `truncErr: 0.410323`, `10327.09 MiB`) row in `denseMpsScaling`.
   - Upgrade the Verified Hardware Proof panel in `frontend/src/App.tsx` to display a crisp, side-by-side **Cross-Vendor Superconducting QPU Proof (IBM Heron r2 `ibm_marrakesh` vs. IQM Resonance `garnet`)** comparison card (comparing topology, transpiled depth `241` vs `145`, 2Q gates `108` vs `91`, raw optimal `"010101"` hit rate `4.69%` vs `#1 mode 9.38%`, job IDs, and top bitstring bar charts), plus updated `N=27` & `chi=192` GPU cards/rows.
   - **STRICT ANTI-AI-SLOP BAN:** ZERO purple/violet/indigo hexes (`#6366f1`, `#8b5cf6`, `#a855f7`, `#4f46e5`, `#4338ca`, `#7c3aed`, `blur-3xl`), ZERO hype copy (`Unlock`, `Supercharge`, `Revolutionize`, `Seamless`, `Next-gen AI`, `Game-changer`), keep deep teal `#0f766e` / slate / amber editorial hierarchy, responsive at `1440px` and `390px` with zero horizontal overflow.
3. **Tests (`tests/unit/test_batch4_cross_vendor_paper_sync.py`):**
   - Verify `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=tmp_path)` succeeds and writes non-empty `.pdf` & `.png` without dirtying tracked `paper/figures/`.
   - Verify `paper/main.tex` and `frontend/src/data/verifiedHardwareBenchmarks.ts` both contain exact verified IDs and numbers (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `dcbrknco36ts73d685m0`, `145`, `91`, `63233.2` / `63.23`, `31907.62` / `31.91`, `0.4103`).
   - Verify zero forbidden purple/violet/indigo hexes in edited frontend files.

### Task 2 Acceptance Criteria (Push ONLY to `origin/exp/batch4-cross-vendor-frontend-paper-sync`)
- `python -m pytest -q` PASSES ALL existing `62` + new Batch 4 tests.
- `ruff check paper/build_paper_and_figures.py tests/unit/test_batch4_cross_vendor_paper_sync.py` = `0` issues.
- `cd frontend && npm ci && npx tsc --noEmit && npm run build` exits `0` with `0` errors.
- Do NOT commit binary `.pdf`/`.png` build artifacts.
- Write `docs/EXP_BATCH4_FRONTEND_PAPER_LOG.md` with exact verification outputs.

---

## 3. Universal Hygiene & Verification Checklist (BOTH AGENTS)

- **Read Before Edit:** Read target files before modifying; keep diffs minimal and root-cause clean.
- **Zero Code/UI Slop:** No bare `except:`, no silent `except Exception: pass`, no `_v2`/`_temp` duplicate files, no `TODO`/`FIXME`/`NotImplementedError`, no purple/indigo AI gradients, no hype copy.
- **Strict Git Authorship:**
  ```bash
  git config user.name "Pushkar Kumar"
  git config user.email "pushkar@users.noreply.github.com"
  ```
  NEVER include `Co-Authored-By:` or AI/agent mentions anywhere in commits, code, or docs.
- **Push ONLY to your assigned `exp/batch4-*` branch.** Report commit SHA, exact `pytest` / `ruff` / `tsc` / `vite build` output, and changed file list.
