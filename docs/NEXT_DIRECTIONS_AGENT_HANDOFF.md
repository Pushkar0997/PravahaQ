# PravahaQ — Active 2-Task Agent Handoff (Batch 3 — `2026-12-08 13:38 IST`)

**Last Repo Sync:** `2026-12-08 13:38 IST` (ALL 3 GitHub Actions CI workflows **GREEN**; **LIVE REAL QPU RUN SUCCEEDED** on **156-qubit IBM Heron r2 `ibm_marrakesh`** — Job ID `dcbrknco36ts73d685m0`, `512` shots, raw hardware `best_bitstring="010101"`, **`is_valid=true`**, **`F(x)=7.167322`**, **`hamming_distance=0`** matching exact optimum!; PLUS **Batch 2 `Tyrone` Tesla T4 GPU** live-verified **`22.03×` dense-MPS (`chi=128`)**, **`21.33×` `BF-DCQO` (`N=22`)**, **`N=26` (`67.11M` amps) in `29.76s` (`4.25 GiB` VRAM)**, and **#1 `48V/6Q` adjoint `L-BFGS-B` `MultistagePCE` (`67.720`)**!).

> **CURRENT ACTIVE DIRECTIVE — BATCH 3 (2 DISJOINT HIGH-IMPACT TRACKS):**
> 1. **TASK 1 (Agent 1 — Branch `exp/batch3-iqm-qpu-and-paper-fig10`):** Build the opt-in **IQM Resonance hardware adapter** (`src/pravaha_q/solvers/iqm_runtime_hardware.py` + `experiments/run_iqm_qpu_smoke.py` mirroring `ibm_runtime_hardware.py` with `0`-credit `--dry-run`, `IQM_TOKEN`/`IQM_API_Key` lookup, `max_shots_cap`, zero token leakage, and mocked unit tests) AND add **Figure 10** (`fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu`) + updated live empirical tables/subsection to `paper/build_paper_and_figures.py` & `paper/main.tex` wired directly to the committed Batch 2 `Tyrone` & `ibm_marrakesh` QPU JSON artifacts!
> 2. **TASK 2 (Agent 2 — Branch `exp/batch3-frontend-verified-hardware-panel`):** Wire ALL committed live hardware proof (`Tyrone` Tesla T4 `22.03×` dense-MPS + `N=8..26` `67.11M`-amp BF-DCQO + `#1 48V` adjoint PCE + `73.1%` ZNE + **real IBM Heron r2 `ibm_marrakesh` job `dcbrknco36ts73d685m0`**) into the **PravahaQ Frontend** (`frontend/src/data/verifiedHardwareBenchmarks.ts` + clean editorial "Verified Hardware Runs" view in `frontend/src/App.tsx` & styles), preserving zero AI slop (no purple/violet/indigo gradients, no hype copy) and `npm run build` + `tsc --noEmit` passing cleanly!
>
> **Hard Branch Isolation (NON-NEGOTIABLE):**
> - **NEVER commit or push directly to `main`** and **NEVER edit `main`-owned files** (`AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `.github/workflows/*`, `experiments/results/*`).
> - Stay strictly inside your single assigned branch & its `Exclusively Owned Files` below.
> - Author all commits solely as **Pushkar Kumar** — **NEVER** add `Co-Authored-By:` or AI/agent attribution.

---

## 0. Live Branch Status & Strict 2-Task Ownership Board (READ FIRST!)

| Branch | Active? | Assigned Agent | Base / Status | Exclusively Owned Files (DO NOT EDIT OUTSIDE!) | EXACT SINGLE TASK TO COMPLETE |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`main`** | **LOCKED** | **Lead Coordinator / Reviewer ONLY** | Live IBM `ibm_marrakesh` + Batch 2 `Tyrone` synced (`55/55` PASS, CI GREEN) | `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `.github/workflows/*`, `experiments/results/*` | Audit Batch 3 pushes, merge wins, run live IQM Resonance & optional `N=27`/`chi=256` GPU checks. |
| **`exp/batch3-iqm-qpu-and-paper-fig10`** | **ACTIVE — TASK 1 (Batch 3)** | **Agent 1 (IQM Adapter & Paper Fig 10)** | Branch off `origin/main` | `src/pravaha_q/solvers/iqm_runtime_hardware.py`, `experiments/run_iqm_qpu_smoke.py`, `paper/build_paper_and_figures.py`, `paper/main.tex`, `tests/unit/test_iqm_adapter_and_batch3_paper.py`, `docs/EXP_BATCH3_IQM_PAPER_LOG.md` | **TASK 1:** Opt-in `IQMRuntimeHardwareSession` + `--dry-run` CLI (0-credit guard + mocked tests) AND live-data **Figure 10** (`22.03×` dense-MPS, `N=8..26` T4 scaling, `#1 48V` adjoint PCE, live `ibm_marrakesh` QPU histogram) in `paper/build_paper_and_figures.py` & `paper/main.tex`. |
| **`exp/batch3-frontend-verified-hardware-panel`** | **ACTIVE — TASK 2 (Batch 3)** | **Agent 2 (Frontend Hardware Telemetry)** | Branch off `origin/main` | `frontend/src/data/verifiedHardwareBenchmarks.ts`, `frontend/src/App.tsx`, `frontend/src/styles/obsidian-design-system.css`, `frontend/src/types/engine.ts`, `docs/EXP_BATCH3_FRONTEND_LOG.md` | **TASK 2:** Add a clean, evidence-checked **Verified Hardware Benchmarks (`Tyrone` Tesla T4 + IBM Heron r2 `ibm_marrakesh`)** section/tab to the editorial SaaS UI with interactive charts & exact job provenance (`dcbrknco36ts73d685m0`), passing `tsc --noEmit` & `npm run build` with 0 AI-slop aesthetics. |

---

## 1. TASK 1 — Agent 1 (`exp/batch3-iqm-qpu-and-paper-fig10`): IQM Resonance Adapter + Paper Figure 10 (Batch 2 GPU + Live IBM QPU)

### Exact Requirements
1. **`src/pravaha_q/solvers/iqm_runtime_hardware.py` & `experiments/run_iqm_qpu_smoke.py`:**
   - Mirror the clean safety architecture of `ibm_runtime_hardware.py` & `run_ibm_qpu_smoke.py`:
     - Read token from `api_token` or env (`IQM_TOKEN` or `IQM_API_Key`), default `server_url="https://resonance.meetiqm.com/"`, `quantum_computer="garnet"`, `live_hardware=False`, `max_shots_cap=2048`.
     - `inspect_backend()` queries `iqm.qiskit_iqm.IQMProvider` (zero credits / zero jobs submitted!).
     - When `live_hardware=True`: enforces `1 <= shots <= max_shots_cap`, compiles canonical `QuantumCircuitIR` -> `circuit_ir_to_qiskit` -> single-register `qc.measure(range(n), range(n))`, transpiles for the IQM backend, submits via `backend.run(transpiled_qc, shots=self.shots)`, reverses little-endian Qiskit counts to PravahaQ big-endian, and returns `SolverResult(execution_mode=ExecutionMode.HARDWARE, metadata={..., "is_fallback": False, "job_id": ...})`.
     - Never print, log, or leak the IQM token anywhere.
   - `experiments/run_iqm_qpu_smoke.py`: defaults to `--dry-run` (0 credits), requires BOTH `--submit --confirm-live-qpu` for real submission, saves sanitized JSON artifact to `experiments/results/qpu_runs/`.
2. **`paper/build_paper_and_figures.py` & `paper/main.tex`:**
   - Add `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=None)` reading **100% live** from:
     - `experiments/results/tyrone_runs_batch2/summary.json` (`dense-mps` `N=10..16, chi=16..128`, **`22.03×`** at `N=16, chi=128`, plus `#1 48V` adjoint PCE `67.720`)
     - `experiments/results/tyrone_runs_batch2/bfdcqo_n24_gpu.json` & `bfdcqo_n26_gpu.json` (`N=22` `1.62s` `21.33×`, `N=24` `6.46s`, `N=26` `29.76s` `67.11M` amps)
     - `experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json` (real **IBM Heron r2 `ibm_marrakesh`**, job `dcbrknco36ts73d685m0`, top measured QPU bitstrings + raw valid optimal `"010101"` at `F(x) = 7.167322`, `hamming_distance = 0`).
   - Use clean academic colors (Navy `#0F172A`, Teal `#0F766E`, Amber `#D97706`, Crimson `#BE123C` — ZERO purple/violet!).
   - Wire Figure 10 into `build_paper_and_figures.py` and add a concise, evidence-checked subsection in `paper/main.tex` citing `ibm_marrakesh` (`dcbrknco36ts73d685m0`), `22.03×` dense-MPS (`chi=128`), `21.33×` `N=22` / `N=26` (`67.11M` amps), and `#1 48V` adjoint PCE (`67.720`).
3. **Tests (`tests/unit/test_iqm_adapter_and_batch3_paper.py`):**
   - Mocked `iqm.qiskit_iqm.IQMProvider` test verifying `inspect_backend()` (0 credits), `live_hardware=True` single-register `measure` + big-endian reversal + `max_shots_cap` + zero token leakage + CLI dual-flag guard.
   - `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=tmp_path)` builds non-empty `.pdf` & `.png` without dirtying tracked `paper/figures/`.
   - Cross-check exact numbers cited in `paper/main.tex` (`dcbrknco36ts73d685m0`, `ibm_marrakesh`, `22.03`, `21.33`, `29.76`, `67.720`, `7.167`) against the committed JSON files!

### Task 1 Acceptance Criteria (Push ONLY to `origin/exp/batch3-iqm-qpu-and-paper-fig10`)
- `python -m pytest -q` PASSES ALL existing `55` + new tests (0 warnings regressions).
- `ruff check` = `0` issues; do NOT commit binary `.pdf`/`.png` build outputs.
- Write `docs/EXP_BATCH3_IQM_PAPER_LOG.md` with exact verification output.

---

## 2. TASK 2 — Agent 2 (`exp/batch3-frontend-verified-hardware-panel`): Verified Hardware Telemetry Panel (Tyrone Tesla T4 + Live IBM Heron r2)

### Exact Requirements
1. **Create `frontend/src/data/verifiedHardwareBenchmarks.ts`:**
   - Transcribe the **EXACT verified metrics** from the committed JSON files in `experiments/results/tyrone_runs/`, `experiments/results/tyrone_runs_batch2/`, and `experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json` (with exact provenance metadata: git SHA, date `2026-12-08`, hardware model, `job_id = "dcbrknco36ts73d685m0"`):
     - **Real QPU Execution (`ibm_marrakesh`, 156Q Heron r2):** `512` shots, `108` transpiled 2Q gates, depth `241`, raw valid `"010101"` (`24` counts, `F(x) = 7.167322`, `0` Hamming repair), plus top-10 measured QPU bitstring distribution.
     - **Tesla T4 `BF-DCQO` Scaling (`N = 8..26`):** CPU vs T4 `c128` vs T4 `c64` (`21.33×` at `N=22`, `6.46s` at `N=24`, `29.76s` at `N=26` / `67.11M` states).
     - **Dense-MPS Bond-Dimension Crossover (`chi = 16..128`):** CPU vs T4 `c64` (`22.03×` at `N=16, chi=128`: `15.15s` vs `333.79s`, validating `chi >= 64` auto-routing).
     - **5-Seed Multi-Scale Ablation (`8Q`, `12Q`, `48V/6Q`, `84V/7Q`):** `100%` repaired feasibility, adjoint `L-BFGS-B` `MultistagePCE` ranking **#1 on `48V/6Q` (`67.720`)** vs `greedy_repair` (`68.030`), `simulated_annealing` (`69.969`), `random_repair` (`77.312`).
     - **Hardware-Calibrated ZNE (`p_2q = 0.0..0.035`):** `73.1%` error reduction at `p_2q = 0.001` (`19.540 -> 17.701` vs ideal `17.023`), with honest high-noise saturation note at `p_2q = 0.035`.
2. **Integrate Clean Editorial Hardware Proof Section into `frontend/src/App.tsx` & `frontend/src/styles/obsidian-design-system.css`:**
   - Match the existing clean editorial SaaS design system already in `App.tsx` (warm neutral surface hierarchy, sharp typography, crisp data tables & SVG/CSS bar charts, Plain English / Math mode support).
   - **STRICT ANTI-AI-SLOP BAN:** ZERO purple/violet/indigo hexes or Tailwind gradients (`#6366f1`, `#8b5cf6`, `#a855f7`, `blur-3xl`), ZERO generic hype copy (`Unlock`, `Supercharge`, `Revolutionize`, `Seamless`, `Next-gen AI`), ZERO emoji clutter! Clearly label every panel as **Verified Offline Artifact (2026-12-08)** vs **Live Interactive Simulator** (preserving the Live/Demo honesty boundary!).
   - Responsive at both desktop (`1440px`) and mobile (`390px`) with zero horizontal overflow.
3. **Verification:**
   - Run `cd frontend && npm ci && npx tsc --noEmit && npm run build` (must exit `0` with `0` TypeScript or Vite build errors!).
   - Verify ZERO forbidden purple/violet hexes (`#6366f1`, `#8b5cf6`, `#a855f7`, `#7c3aed`) or banned hype words in all edited frontend files.
   - Write `docs/EXP_BATCH3_FRONTEND_LOG.md` documenting build output and exact artifact parity.
