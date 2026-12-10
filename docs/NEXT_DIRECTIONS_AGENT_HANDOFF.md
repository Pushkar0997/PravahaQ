# PravahaQ — Active 2-Task Agent Handoff (Batch 5 — `2026-12-10 13:20 IST`)

**Last Repo Sync:** `2026-12-10 13:20 IST` (Batch 4 merged & verified on `main` @ `5e1cfbe`: **ALL 3 GitHub Actions workflows GREEN**, **Vercel production deploy `pravaha-q.vercel.app` GREEN**, `72/72` pytest PASS, `ruff` clean, `anti_slop_check --strict` = `0` findings, live browser QA `1440×900` & `390×844` = `0` console errors / `0` overflow!).

> **CURRENT ACTIVE DIRECTIVE — BATCH 5 (FIRST-TIME USER ONBOARDING, SIMPLE NAVIGATION & ZERO-CONFUSION CLI + WEB UX):**
> A brand-new researcher or engineer landing on `pravaha-q.vercel.app` or installing `pravaha-q` should understand what PravahaQ does in **10 seconds**, run a real result in **30 seconds**, and never hit confusing controls, walls of scroll, or accidental localhost error banners!
> 1. **TASK 1 (Agent 1 — Branch `exp/batch5-cli-onboarding-ux`):** Upgrade `src/pravaha_q/cli.py` (keeping 100% backward compatibility with all existing `optimize` and `compile` flags!) to add **zero-friction onboarding commands** (`pravaha-q demo`, `pravaha-q benchmarks`, `pravaha-q doctor`), grouped `--help` with copy-pasteable examples, friendly no-arg quickstart output, and actionable error messages; add comprehensive unit tests in `tests/unit/test_batch5_cli_onboarding_ux.py`.
> 2. **TASK 2 (Agent 2 — Branch `exp/batch5-web-navigation-onboarding-ux`):** Restructure the React/TS website (`frontend/src/App.tsx`, `frontend/src/styles/obsidian-design-system.css`, `frontend/src/types/engine.ts`) from one long 1,551-line vertical scroll into a **clean, calm, 4-tab navigable app** (`Overview`, `Playground`, `Hardware Proof`, `Quickstart & CLI`) with progressive disclosure (Simple vs. Advanced physics controls), an interactive CLI/Python snippet generator, and NO accidental `localhost:8000` red-error button in the top navbar!
>
> **CRITICAL VERCEL CI RULE (NEW — READ!):**
> - **NEVER push intermediate/incomplete WIP commits to GitHub!** Verify `npx tsc --noEmit && npm run build` (and `python -m pytest -q`) locally FIRST, then make **1 clean commit** and push once — Vercel auto-builds every pushed branch commit and emails Pushkar if a WIP commit breaks TypeScript!
>
> **Hard Branch Isolation (NON-NEGOTIABLE):**
> - **NEVER commit or push directly to `main`** and **NEVER edit `main`-owned files** (`AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `.github/workflows/*`, `experiments/results/*`, `README.md`, `paper/*`).
> - Stay strictly inside your single assigned branch & its `Exclusively Owned Files` below.
> - Author all commits solely as **Pushkar Kumar** — **NEVER** add `Co-Authored-By:` or AI/agent attribution.

---

## 0. Live Branch Status & Strict 2-Task Ownership Board (READ FIRST!)

| Branch | Active? | Assigned Agent | Base / Status | Exclusively Owned Files (DO NOT EDIT OUTSIDE!) | EXACT SINGLE TASK TO COMPLETE |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`main`** | **LOCKED** | **Lead Coordinator / Reviewer ONLY** | Batch 4 synced (`5e1cfbe`, `72/72` PASS, CI + Vercel GREEN) | `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `.github/workflows/*`, `experiments/results/*`, `README.md`, `paper/*` | Audit Batch 5 pushes, run live browser QA (`1440×900` + `390×844`) & CLI walkthrough, merge wins, and prepare public release. |
| **`exp/batch5-cli-onboarding-ux`** | **ACTIVE — TASK 1 (Batch 5)** | **Agent 1 (CLI Onboarding & DX)** | Branch off `origin/main` | `src/pravaha_q/cli.py`, `tests/unit/test_batch5_cli_onboarding_ux.py`, `docs/EXP_BATCH5_CLI_UX_LOG.md` | **TASK 1:** Add `pravaha-q demo`, `pravaha-q benchmarks`, and `pravaha-q doctor`; clean grouped `--help` with examples; helpful no-arg guide; actionable validation errors; 100% backward-compatible with all existing Batch 4 `optimize` & `compile` flags/tests. |
| **`exp/batch5-web-navigation-onboarding-ux`** | **ACTIVE — TASK 2 (Batch 5)** | **Agent 2 (Web App Navigation & UX)** | Branch off `origin/main` | `frontend/src/App.tsx`, `frontend/src/styles/obsidian-design-system.css`, `frontend/src/types/engine.ts`, `docs/EXP_BATCH5_WEB_UX_LOG.md` | **TASK 2:** Refactor website into a crisp, zero-confusion **4-tab workspace** (`Overview`, `Playground`, `Hardware Proof`, `Quickstart & CLI`), hide advanced physics sliders behind progressive disclosure, move Local FastAPI connect out of topbar so live visitors never trigger a red `localhost` error, and add an interactive CLI/Python Quickstart builder. |

---

## 1. TASK 1 — Agent 1 (`exp/batch5-cli-onboarding-ux`): Zero-Confusion CLI Onboarding (`demo`, `benchmarks`, `doctor`, Guided Help)

### Why This Matters
Right now, running bare `pravaha-q` dumps terse `argparse` usage and exits `1`, and `pravaha-q optimize --help` lists 13 mixed flags with no grouping or examples. A brand-new researcher or engineer trying PravahaQ for the first time should immediately succeed in 1 command without reading source code!

### Exact Requirements
1. **Upgrade `src/pravaha_q/cli.py` (100% backward-compatible with all Batch 4 tests & `README.md` commands!):**
   - **Friendly no-argument entry (`pravaha-q` with no subcommand):**
     - Print a crisp, clean welcome & 4-command quickstart card (`pravaha-q demo`, `pravaha-q benchmarks`, `pravaha-q doctor`, `pravaha-q optimize --domain portfolio ...`, `pravaha-q compile ...`) and exit `0` (NOT a confusing error dump!). *Note: check existing `test_batch4_cli_sdk_generic_hubo.py` first to verify whether any test asserts a specific return code for bare `main([])`—preserve any existing test expectation!*
   - **New `demo` subcommand (`pravaha-q demo [--seed 42]`):**
     - Runs a fast (`<3s`), deterministic 2-part guided tour using `PravahaClient`:
       1. Coupled Edge-AI & Microgrid (`2N, 3T, 1R`, 6Q `bf_dcqo` `native`) showing exact optimal bitstring `"010101"`, `is_feasible = True`, `operational_cost_f = 7.167322`, `hamming = 0`.
       2. Markowitz Portfolio Optimization (`6` assets, `budget_k = 3`, 3-body cubic sector triad, `bf_dcqo` `native`) showing selected assets, expected return, variance, and budget validity.
     - Prints clean human-readable output (plain ASCII/Unicode borders, zero emoji clutter) + 3 concrete "Try Next" commands (`benchmarks`, `compile`, `optimize --domain maxcut`).
   - **New `benchmarks` subcommand (`pravaha-q benchmarks [--json]`):**
     - Reads verbatim from the committed JSON artifacts under `experiments/results/` (`qpu_smoke_least_busy_20261208T080557Z.json`, `iqm_smoke_garnet_20261208T083351Z.json`, `tyrone_runs_batch2/summary.json`, `tyrone_runs_batch2/bfdcqo_n24_gpu.json`, `tyrone_runs_batch2/bfdcqo_n26_gpu.json`, `tyrone_runs_batch2/batch3_gpu_stretch.json`) and prints crisp summary tables for:
       1. Cross-Vendor Superconducting QPUs (IBM Heron r2 `ibm_marrakesh` vs. IQM Resonance `garnet`, with exact job IDs, depth, 2Q gates, optimal share, `F(x)`).
       2. NVIDIA Tesla T4 GPU Scaling (`BF-DCQO` `N=22` `21.33×` through `N=27` `63.23s`; Dense-MPS `chi=128` `22.03×` and `chi=192` `31.91s`).
     - Handles missing results directory cleanly with an actionable message if installed outside a git checkout (no bare `except:`!).
   - **New `doctor` subcommand (`pravaha-q doctor [--json]`):**
     - Safely checks local runtime readiness without EVER printing secrets/tokens:
       - Python version, platform, core packages (`numpy`, `scipy`, `qiskit`, `pennylane`, `cirq`, `qiskit_ibm_runtime`, `cupy` + CUDA device check if available).
       - Env variable *presence only* (`IBM_QUANTUM_TOKEN`: `configured` / `not set`, `IQM_API_Key` or `IQM_TOKEN`: `configured` / `not set`) — NEVER print even a single character of any token value!
       - Prints a clean readiness summary (`Local Simulators`, `GPU Acceleration`, `Live QPU Credentials`).
   - **Grouped, Example-Rich `--help` & Actionable Errors:**
     - Use `argparse.RawDescriptionHelpFormatter` with copy-pasteable `Examples:` epilogs on top-level, `optimize`, and `compile`.
     - Group `optimize` arguments cleanly into `Problem Selection`, `Solver & Compression`, and `Mitigation & Output`.
     - Give actionable errors: e.g., when `--domain json` is used without `--input-json`, print the minimal JSON schema example; when `--algorithm pce` gets a `--qubits` value too small for the problem's variable count, tell the user the exact minimum `--qubits` required!
2. **Tests (`tests/unit/test_batch5_cli_onboarding_ux.py`):**
   - Test `demo`, `benchmarks` (text + `--json` verifying both IBM & IQM job IDs and `N=27`/`chi=192`), `doctor` (text + `--json` verifying that fake `IBM_QUANTUM_TOKEN="SECRET_DO_NOT_LEAK_123"` / `IQM_API_Key="IQM_SECRET_999"` set via `monkeypatch.setenv` NEVER appear anywhere in stdout/stderr!).
   - Test `--help` examples, `--domain json` missing file actionable error, and all existing Batch 4 CLI commands still passing.

### Task 1 Acceptance Criteria (Push ONLY 1 clean commit to `origin/exp/batch5-cli-onboarding-ux`)
- `python -m pytest -q` PASSES ALL `72` existing + new Batch 5 tests (`0` COBYLA warnings).
- `ruff check src/pravaha_q/cli.py tests/unit/test_batch5_cli_onboarding_ux.py` = `0` issues.
- Zero bare `except:`, zero `TODO`/`FIXME`/`NotImplementedError`, zero secret leakage.
- Write `docs/EXP_BATCH5_CLI_UX_LOG.md` with exact observed outputs of `demo`, `benchmarks`, `doctor`, and `pytest`.

---

## 2. TASK 2 — Agent 2 (`exp/batch5-web-navigation-onboarding-ux`): Clean 4-Tab Web Navigation, Progressive Disclosure & Interactive Quickstart

### Why This Matters
Right now `frontend/src/App.tsx` is a 1,551-line vertical wall where a first-time visitor lands on Edge-AI jargon, sees `"Animate Optimization"` (which only flashes 4 cards), faces 9 intimidating physics sliders in the middle, can accidentally click `Interactive Sandbox` in the topbar and trigger a **scary red `localhost:8000 Backend unreachable` error** on `pravaha-q.vercel.app`, and has to scroll past 2,500px to even discover the live IBM Heron r2 + IQM Garnet QPU proof!

### Exact Requirements
1. **Clean 4-Tab Top Workspace Navigation (`frontend/src/types/engine.ts`, `frontend/src/App.tsx`, `frontend/src/styles/obsidian-design-system.css`):**
   - Add a crisp top-level navigation state (`activeView: "overview" | "playground" | "hardware" | "quickstart"`) in the header (plus hash sync `#overview`, `#playground`, `#hardware-proof`, `#quickstart` so deep links keep working!):
     1. **`Overview`** (Default landing screen — scannable in 10 seconds, fits cleanly without overwhelming scroll):
        - Clear, honest, domain-agnostic hero headline (Plain English: *"Quantum & GPU optimization for complex scheduling, portfolios, and grids."* | Quantum & Math: *"Domain-agnostic 3-body HUBO, BF-DCQO, Multistage PCE, and cross-vendor QPU benchmarks."*).
        - Two real primary CTAs that navigate directly to value: **`Explore Verified QPU Proof`** (switches to `hardware`) and **`Try Interactive Playground`** (switches to `playground`), plus a subtle link **`Run CLI in 60s`** (switches to `quickstart`).
        - 4 Verified Headline KPI Cards pulled from `VERIFIED_HARDWARE_BENCHMARKS` (IBM Heron r2 + IQM Garnet both hitting `"010101"` `F=7.167` with `#1` mode `9.38%` on IQM; Tesla T4 `22.03×` Dense-MPS & `N=27` `134.22M` amps; `21.33×` `BF-DCQO`; `73.1%` ZNE bias cut at `p_2q=0.001`).
        - 3 Clean "Choose Your Path" Cards so a new visitor immediately knows where to go:
          - **Researchers & Physicists** → Inspect cross-vendor IBM vs. IQM job IDs, GPU crossovers & honest ZNE limits (`hardware`).
          - **Engineers & Builders** → Test Edge-AI, Portfolio, or Max-Cut via the 60-second CLI & Python SDK (`quickstart`).
          - **Interactive Exploration** → Stress-test real-time cluster routing & thermal overload safety net in-browser (`playground`).
        - Keep the concise 4-step pipeline explainable visual cleanly here (or compactly below the path cards).
     2. **`Playground`** (Interactive Browser Simulator — simple by default!):
        - Prominent calm banner: `In-Browser Deterministic Simulator — zero setup required`.
        - Show **ONLY** the 3 one-click Scenarios (`Balanced Office Load`, `Peak AI Traffic`, `Thermal Overload Stress Test`) + `Algorithm` selector + basic `Nodes / Tasks` sliders by default.
        - Tuck technical physics controls (`Power Modes`, `Capacity Scale`, `SDK`, `Topology`, `PCE Qubits`, `Lambda1/Lambda2`, `CVaR Alpha`, `3-Body Cubic Toggle`) inside a clean collapsible **`Advanced Physics & Penalty Settings`** toggle (collapsed by default so newcomers aren't intimidated!).
        - Keep the interactive SVG Cluster Routing Diagram, Convergence & Classical Baseline comparison, and Technical Deep-Dive Drawer (`Circuit IR` / `Heatmap` / `Specs`) cleanly organized right next to it.
     3. **`Hardware Proof`** (`#hardware-proof` — Verified Real Hardware Artifacts):
        - Preserve ALL 4 verified sub-tabs (`Cross-Vendor QPUs (IBM + IQM)`, `Tesla T4 GPU (Up to 27Q)`, `5-Seed Ablation`, `ZNE Noise Limits`) with **100% of the verified data** from `VERIFIED_HARDWARE_BENCHMARKS` verbatim! (Do NOT remove any job IDs, `N=27`, `chi=192`, or comparison tables — existing Batch 4 tests verify them!).
        - Add a subtle mobile-only scroll hint (`Swipe table horizontally →`) above wide comparison tables on `<768px` screens.
     4. **`Quickstart & CLI`** (Guided 60-Second Onboarding + Local FastAPI Connection):
        - Interactive **CLI Command Builder**: pick Domain (`Edge-AI Microgrid`, `Portfolio Optimization`, `Weighted Max-Cut`, `Custom JSON HUBO`), Algorithm (`BF-DCQO`, `Multistage PCE`, `IQO-BnB`, `MPS`), and SDK (`Native`, `Qiskit`, `PennyLane`, `Cirq`) → updates a crisp, copy-pasteable `pravaha-q optimize ...` command AND matching 5-line Python SDK snippet in real time, with 1-click Copy buttons!
        - Also show the 3-step install & guided commands (`pip install -e ".[dev,quantum]"`, `pravaha-q demo`, `pravaha-q benchmarks`, `pravaha-q doctor`).
        - Move the **"Connect Local FastAPI Backend (`http://localhost:8000`)"** toggle cleanly into a clearly labeled `"Local Developer Mode (Optional)"` card here — **REMOVE the accidental `Interactive Sandbox` toggle from the top navbar** so visitors on `pravaha-q.vercel.app` can NEVER accidentally trigger a scary red `Backend unreachable` banner!
2. **Design & Accessibility Craft (Strict Rules):**
   - Preserve the existing warm-paper editorial design system (`#fafafa` / `#ffffff` surfaces, `#0f172a` ink, `#0f766e` deep teal accent, `#d97706` amber, `#059669` emerald).
   - **STRICT BAN:** ZERO purple/violet/indigo hexes (`#6366f1`, `#8b5cf6`, `#a855f7`, `#4f46e5`, `#4338ca`, `#7c3aed`, `blur-3xl`), ZERO hype copy (`Unlock`, `Supercharge`, `Revolutionize`, `Seamless`, `Next-gen AI`, `Game-changer`), ZERO emoji clutter.
   - Keep `Plain English` / `Quantum & Math` toggle in the topbar, keep mobile header compact (`position: static` below `768px`), and ensure `0` horizontal overflow at `1440×900` and `390×844` with clear keyboard focus states and `aria-current` / `role="tablist"` accessibility.
   - Do NOT edit `frontend/src/data/verifiedHardwareBenchmarks.ts` (keep it untouched and verbatim!).

### Task 2 Acceptance Criteria (Push ONLY 1 clean commit to `origin/exp/batch5-web-navigation-onboarding-ux`)
- Run `cd frontend && npm ci && npx tsc --noEmit && npm run build` BEFORE committing — must exit `0` with `0` errors!
- Run `python -m pytest tests/unit/test_batch4_cross_vendor_paper_sync.py -q` — must PASS (zero regressions on verified hardware checks or forbidden hex checks).
- **Push ONLY ONCE after build & tests are 100% green** (prevents Vercel WIP failure emails!).
- Write `docs/EXP_BATCH5_WEB_UX_LOG.md` documenting exact build output and UX improvements.

---

## 3. Universal Hygiene Checklist (BOTH AGENTS)
- Read target files completely before editing; minimal clean diffs.
- Strict git authorship: `Pushkar Kumar` only — NEVER add `Co-Authored-By:` or AI attribution.
- Push ONLY to your assigned `exp/batch5-*` branch.
