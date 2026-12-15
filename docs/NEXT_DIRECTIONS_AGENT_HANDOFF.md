# PravahaQ — Active 2-Task Agent Handoff (Pre-Share Credibility & Data-Truth Cleanup Pass — `2026-12-15`)

**Last Repo Sync:** `2026-12-15` (`main` @ `e69713d` + this handoff commit; `78/78` pytest PASS, GitHub Actions GREEN, Vercel `pravaha-q.vercel.app` GREEN, Strategy & `>= 3/8` Outreach Validation Gate locked in `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`).

> **CURRENT ACTIVE DIRECTIVE — PRE-SHARE CREDIBILITY & DATA-TRUTH CLEANUP PASS (2 DISJOINT CLOUD NEON WORKERS):**
> Before sending Stage-1 outreach DMs to Qiskit/quantum researchers, we are eliminating every credibility risk, hardcoded/synthetic paper figure, cross-surface metric desync, and live web UX defect.
> **SCOPE LOCK (NON-NEGOTIABLE):** Do **NOT** add new solver features, hosted SaaS login, BYOK QPU credential forms, or MCP servers (the `>= 3/8` researcher validation gate in `docs/PRODUCT_DIRECTION_AND_OUTREACH.md` remains locked).
>
> 1. **TRACK 1 (Cloud Neon Worker 1 — Branch `exp/preshare-track1-truth-paper-cli-api`):** Purge all fabricated/hardcoded arrays from paper figures (`Fig 5`, `Fig 7`, `Fig 8`) and unsourced abstract/body claims in `paper/main.tex`; fix `paper_tables.tex` LaTeX escaping via `experiments/run_full_frontier_benchmarks.py` and commit truthful recomputed `frontier_benchmark_results.json` + `paper_tables.tex`; sync all `2026-12-10` live artifacts (`10Q ibm_fez`, `24A` 3-body Portfolio GPU, `N=20 chi=128` MPS, 3-seed `N=22` variance) and `pravaha-q demo/doctor/benchmarks` into `README.md`, `paper/main.tex`, `paper/build_paper_and_figures.py`, and `src/pravaha_q/cli.py`; fix notebook link label; fix `vinstalled` formatting in `doctor`; fix `api/main.py` CORS security anti-pattern; and update Track 1 unit tests.
> 2. **TRACK 2 (Cloud Neon Worker 2 — Branch `exp/preshare-track2-frontend-vercel-polish`):** Sync all `2026-12-10` committed JSON artifacts into `frontend/src/data/verifiedHardwareBenchmarks.ts` and the Hardware Proof UI (including interactive `ibm_fez` 10Q validator-vs-blind post-selection comparison); eliminate the ZNE KPI card mismatch (`22.393` vs `22.691`) by sourcing directly from `VERIFIED_HARDWARE_BENCHMARKS`; fix `Connect Local FastAPI` false-green state with a real health-probe state machine + explicit offline error banner; wire real interactive stage detail drawers for Overview Steps 01–04; add explicit *"Browser Heuristic Preview"* framing on Playground; upgrade mobile (`390×844`) tap targets to `>= 44px` and fix `STEP 03` code-box copy clipping; add calm 60fps `prefers-reduced-motion`-safe motion polish without violating the light editorial + deep teal `#0f766e` palette.
>
> **CRITICAL VERCEL CI RULE (READ FIRST!):**
> - **NEVER push intermediate/incomplete WIP commits to GitHub!** Verify all builds and tests locally FIRST, then make **1 clean commit** and push once so Vercel never emails broken WIP builds.
>
> **Hard Branch Isolation & Authorship Lock (NON-NEGOTIABLE):**
> - **NEVER commit or push directly to `main`** and **NEVER edit `main`-owned files** (`AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`, `.github/workflows/*`).
> - Stay strictly inside your single assigned branch and its `Exclusively Owned Files` below.
> - Author all commits solely as **Pushkar Kumar** — **NEVER** add `Co-Authored-By:` or any AI/agent attribution anywhere in commits, PRs, code, or logs.

---

## 0. Live Branch Status & Strict 2-Track Ownership Board (READ FIRST!)

| Branch | Active? | Assigned Agent | Base | Exclusively Owned Files (DO NOT EDIT OUTSIDE!) | EXACT SINGLE TRACK TO COMPLETE |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`main`** | **LOCKED** | **Lead Coordinator / Verifier ONLY** | `origin/main` | `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`, `.github/workflows/*` | Independently audit Track 1 & Track 2 (`pytest`, `ruff`, `anti_slop_check --strict`, LaTeX/figure check, live `1440×900` + `390×844` browser QA), merge both cleanly, verify Vercel + GitHub Actions GREEN. |
| **`exp/preshare-track1-truth-paper-cli-api`** | **ACTIVE — TRACK 1** | **Cloud Neon Worker 1 (Paper, Truth Sync, CLI & API)** | `origin/main` | `paper/main.tex`, `paper/build_paper_and_figures.py`, `experiments/run_full_frontier_benchmarks.py`, `experiments/results/paper_tables.tex`, `experiments/results/frontier_benchmark_results.json`, `README.md`, `src/pravaha_q/cli.py`, `api/main.py`, `tests/unit/test_paper_and_ci_artifacts.py`, `tests/unit/test_batch4_cross_vendor_paper_sync.py`, `tests/unit/test_batch5_cli_onboarding_ux.py`, `docs/EXP_PRESHARE_TRACK1_LOG.md` | **TRACK 1:** Purge synthetic paper figures & unsourced claims; escape `paper_tables.tex` via runner; sync all `2026-12-10` artifacts into paper, README, and `pravaha-q benchmarks`; fix `doctor` `vinstalled` label & notebook wording; fix `api/main.py` CORS; update Track 1 tests. |
| **`exp/preshare-track2-frontend-vercel-polish`** | **ACTIVE — TRACK 2** | **Cloud Neon Worker 2 (Frontend Data Truth & Vercel UX)** | `origin/main` | `frontend/**`, `docs/EXP_PRESHARE_TRACK2_LOG.md` | **TRACK 2:** Sync `2026-12-10` committed JSONs into `verifiedHardwareBenchmarks.ts` + Hardware Proof UI; fix ZNE KPI `22.393` vs `22.691` mismatch; fix `Connect Local FastAPI` false-green offline state; wire interactive Overview Steps 01–04 detail drawer; add *"Browser Heuristic Preview"* badge on Playground; fix `390×844` tap targets (`>= 44px`) & `STEP 03` clipping; calm 60fps `prefers-reduced-motion` polish. |

**Cross-Track Coordination Guardrail (IMPORTANT):**
- `tests/unit/test_batch4_cross_vendor_paper_sync.py` (owned by Track 1) asserts verbatim tokens in `frontend/src/data/verifiedHardwareBenchmarks.ts` AND checks zero forbidden indigo/purple/hype tokens in `frontend/src/{types/engine.ts,data/verifiedHardwareBenchmarks.ts,App.tsx,styles/obsidian-design-system.css}`.
- Therefore:
  - **Track 1** MUST NOT assert newly added Track 2 frontend tokens inside `test_batch4_cross_vendor_paper_sync.py` (since Track 1 runs in isolation before merge). Keep existing Batch 4 frontend token checks intact while adding full Track 1 assertions for `paper/main.tex`, `paper/build_paper_and_figures.py`, `paper_tables.tex`, `README.md`, `cli.py`, and `api/main.py`.
  - **Track 2** MUST preserve ALL existing verbatim Batch 4 tokens in `frontend/src/data/verifiedHardwareBenchmarks.ts` (additive sync only — do not delete or rename existing verified keys/values!) and MUST keep zero forbidden purple/violet/indigo hexes or hype copy across ALL `frontend/**` files.

---

## 1. Committed `2026-12-10` Source-of-Truth Artifacts (Read Verbatim — Zero Invention!)

Both workers MUST read these committed files directly from `origin/main` (do not invent or round inconsistently):
1. **`experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json`** — Live **10-qubit IBM Heron r2 (`ibm_fez`, 156Q)** run on coupled 2-mode Edge-AI + Microgrid (`2N-3T-2R`):
   - Job ID: `dcd696co4aoc73fh4c60`, `1,024` shots, `188` 2Q gates, transpiled depth `328`, `median_2q_error = 0.00268`, `is_fallback = false`.
   - Feasible space: only `26 / 1,024` (`2.54%`) bitstrings are feasible; `ibm_fez` sampled **`108 / 1,024` (`10.55%`) raw feasible shots** (`4.15×` enrichment over uniform sampling) spanning `25 / 26` distinct feasible states.
   - Directly recovered the **exact global optimum `"0101011001"`** (`F = 6.367322`, `4` shots, `hamming = 0`) and #2 optimum `"0101101010"` (`F = 7.581103`, `9` shots).
   - **Key empirical finding:** An infeasible bitstring (`"0101011010"`, `E_ising = 3.091`) sat lower in unbalanced Ising penalty energy than the true feasible optimum (`E_ising = 6.041`), so deterministic validator-filtered post-selection reduced operational cost by **`-37.0%`** compared to blind `argmin(E_ising)` + MILP repair (`10.107 → 6.367`).
2. **`experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json`** — Live Tesla T4 GPU runs:
   - **3-Body Markowitz Portfolio HUBO** (slack-free budget + cubic sector triads): `16` assets (`5` triads) **`3.51×`** (`0.78s` vs `2.73s`), `20` assets (`6` triads, `1.05M` amps) **`13.99×`** (`2.74s` vs `38.36s`), **`24` assets (`8` triads, `16.78M` amps) in `38.80s`** (`1.06 GiB` pool), all valid budgets.
   - **Dense-MPS `N=20, chi=128`**: **`68.60s`** (`5.08 GiB` pool) on Tesla T4.
3. **`experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json`** — Live 3-seed Tesla T4 variance sweep:
   - `BF-DCQO` (`complex64`, on-device `xp`): `N=22` **`1.46 ± 0.01s`** (`0.68%` CV, **`23.67×`** mean speedup vs. 96-core Xeon `34.57s`); `N=24` **`6.50 ± 0.07s`** (`1.08%` CV).

---

## 2. TRACK 1 — Cloud Neon Worker 1 (`exp/preshare-track1-truth-paper-cli-api`)

### Deliverables
1. **Purge Fabricated/Hardcoded Figures (`paper/build_paper_and_figures.py`):**
   - Inspect `generate_fig5_iqo_branch_and_bound` (`L286-321`), `generate_fig7_multi_sdk_benchmarks` (`L370-397`), and `generate_fig8_noise_resilience` (`L400-437`).
   - **ZERO hardcoded synthetic arrays allowed anywhere in `paper/build_paper_and_figures.py`!** Especially eliminate Fig 8's fake ZNE curve (`AR = 0.946` at `p_2Q = 3.5%`, `0.924` at `5.0%`) which contradicts our real Tyrone ZNE data in Fig 9 (`28.373 → 28.894`, `-4.59%`).
   - Replace synthetic Figs 5/7/8 cleanly with **100% live-JSON-driven empirical figures** (or cleanly remove redundant synthetic figures and renumber/update `paper/main.tex` references consistently!), ensuring we plot our real `2026-12-10` artifacts directly from committed JSONs:
     - Live **10Q `ibm_fez` (`dcd696co4aoc73fh4c60`)** feasibility enrichment (`4.15×`) & validator-filtered post-selection (`-37.0%` cost win `10.107 → 6.367` vs. blind `argmin(E_ising)` + MILP repair).
     - Live **3-body Markowitz Portfolio HUBO GPU scaling** (`16A`, `20A` `13.99×`, `24A` `38.80s`) + **`N=20, chi=128` Dense-MPS (`68.60s`)** + **3-seed `N=22`/`N=24` variance** (`1.46 ± 0.01s`, `23.67×`).
     - Live recomputed multi-seed ablation from `experiments/results/frontier_benchmark_results.json` (and 5-seed Tyrone ablation from `experiments/results/tyrone_runs/`).
   - Keep `generate_fig9_tyrone_gpu_and_qem(output_dir=...)` and `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=...)` working and backward-compatible with existing tests (never dirty tracked `paper/figures/` during tests!).
2. **Fix `paper_tables.tex` LaTeX Escaping & Recompute Truthfully (`experiments/run_full_frontier_benchmarks.py`, `experiments/results/paper_tables.tex`, `experiments/results/frontier_benchmark_results.json`):**
   - Fix `experiments/run_full_frontier_benchmarks.py` so every LaTeX cell escapes underscores properly (e.g., `\texttt{CLASSICAL\_REFERENCE}`, `\texttt{SHOT\_SIMULATION}`, `\texttt{IDEAL\_STATEVECTOR}`, or clean human-readable labels with zero raw `_` outside math mode) so `pdflatex` compiles with zero errors.
   - Run `python experiments/run_full_frontier_benchmarks.py` and commit the resulting honest `experiments/results/frontier_benchmark_results.json` and escaped `experiments/results/paper_tables.tex` (replacing the stale 7-identical-`-23.148`-row table on `main`).
3. **Clean & Sync `paper/main.tex`:**
   - Remove unsourced abstract/body claims (`20--35% energy waste`, `<450 ms` on `L39`, and synthetic Fig 7–8 claims `AR >= 0.985`, `8.75x--50x`, `AR > 0.94` on `L176`). Every single metric in `paper/main.tex` must trace directly to a committed JSON artifact or explicit analytical formula.
   - Sync the `2026-12-10` live hardware results (`10Q ibm_fez` `dcd696co4aoc73fh4c60` + validator post-selection finding, `16A/20A/24A` 3-body Portfolio GPU, `N=20 chi=128` MPS, 3-seed `N=22` `23.67×` & `N=24` `6.50 ± 0.07s`) into `paper/main.tex` (abstract, results, tables, figure references).
   - Verify no unescaped `_` in text mode and every `\includegraphics` matches a real figure generated by `paper/build_paper_and_figures.py`.
4. **Sync `README.md` & Honest Notebook Label:**
   - Add the `2026-12-10` live artifacts (`10Q ibm_fez`, `24A` 3-body Portfolio GPU, `N=20 chi=128` MPS, 3-seed `N=22` `23.67×`) cleanly to the Verified Hardware Evidence tables & highlights.
   - Document the zero-confusion CLI commands (`pravaha-q demo`, `pravaha-q benchmarks`, `pravaha-q doctor`) in the 60-second Quickstart alongside `optimize` and `compile`.
   - Rename *"12 Interactive Notebooks"* → **"12 Executable Quick-Demo Notebooks"** (accurate to their 1–2 code cell structure).
   - Keep zero hype copy, zero broken links, and preserve honest limitations (including `84V/7Q` SA vs PCE and `p_2q=0.035` ZNE saturation).
5. **Sync `src/pravaha_q/cli.py`:**
   - Update `pravaha-q benchmarks` (both human-readable text and `--json`) to include the committed `2026-12-10` artifacts (`10Q ibm_fez` `dcd696co4aoc73fh4c60` with `4.15×` enrichment & `-37.0%` post-selection win, `16A/20A/24A` Portfolio GPU, `N=20 chi=128` MPS, and 3-seed `N=22`/`N=24` variance).
   - Fix the minor cosmetic `vinstalled` formatting in `pravaha-q doctor` when a package lacks `__version__` (print `installed` instead of `vinstalled`).
   - Preserve 100% backward compatibility with all Batch 4 & Batch 5 CLI commands and secret-redaction guarantees.
6. **Fix CORS Security Anti-Pattern (`api/main.py`):**
   - Replace `allow_origins=["*"]` + `allow_credentials=True` (`L29-34`) with explicit safe origins (`["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173", "https://pravaha-q.vercel.app"]`, optionally extensible via `PRAVAHA_CORS_ORIGINS` env var) and `allow_credentials=False`.
7. **Update Tests (`tests/unit/test_paper_and_ci_artifacts.py`, `tests/unit/test_batch4_cross_vendor_paper_sync.py`, `tests/unit/test_batch5_cli_onboarding_ux.py`):**
   - Add regression tests verifying:
     - `experiments/results/paper_tables.tex` has zero unescaped `_` in text cells and does NOT contain stale `-23.148`.
     - `paper/main.tex` contains `dcd696co4aoc73fh4c60`, `4.15`, `37.0`, `38.80`, `68.60`, `23.67` and does NOT contain stale unsourced strings (`20\text{--}35\%`, `AR > 0.94`, `AR \ge 0.985`, `8.75\times\text{--}50\times`).
     - `paper/build_paper_and_figures.py` contains zero hardcoded synthetic Fig 5/7/8 arrays (`0.946`, `0.924`, `-23.148`, `0.992, 0.988`).
     - `pravaha-q benchmarks --json` surfaces `dcd696co4aoc73fh4c60`, `batch5_portfolio_and_mps_stretch_gpu`, and `multiseed_t4_variance`; `pravaha-q doctor` never outputs `vinstalled`.
     - `api/main.py` does NOT combine `allow_origins=["*"]` with `allow_credentials=True`.
   - Remember: do NOT assert new Track 2 frontend strings inside `test_batch4_cross_vendor_paper_sync.py` (keep existing Batch 4 frontend checks intact!).

### Track 1 Acceptance Criteria (Push ONLY 1 clean commit to `origin/exp/preshare-track1-truth-paper-cli-api`)
- `python -m pytest -q` PASSES ALL tests (`0` failures, `0` COBYLA warnings).
- `python paper/build_paper_and_figures.py` runs cleanly (writing to temp or clean check; do NOT commit binary `.png`/`.pdf` outputs under `paper/figures/`).
- `ruff check` on all edited Python files = `0` issues.
- Zero bare `except:`, zero `TODO`/`FIXME`/`NotImplementedError`, zero secret leakage, zero `Co-Authored-By:` or AI attribution.
- Write `docs/EXP_PRESHARE_TRACK1_LOG.md` with exact verification command outputs.

---

## 3. TRACK 2 — Cloud Neon Worker 2 (`exp/preshare-track2-frontend-vercel-polish`)

### Deliverables (Exclusively `frontend/**` + `docs/EXP_PRESHARE_TRACK2_LOG.md`)
1. **Sync `2026-12-10` Verified Artifacts (`frontend/src/data/verifiedHardwareBenchmarks.ts` + Hardware Proof UI):**
   - Preserve ALL existing Batch 4 keys and verbatim values (required by `test_batch4_cross_vendor_paper_sync.py`), and add typed verified records transcribed verbatim from:
     - `experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json` (`ibm_fez` 10Q, job `dcd696co4aoc73fh4c60`, `1024` shots, `188` 2Q gates, depth `328`, `108/1024 = 10.55%` raw feasible = `4.15×` enrichment, `25/26` feasible states sampled, exact global optimum `"0101011001"` `F = 6.367322` (`4` shots), #2 `"0101101010"` `F = 7.581103` (`9` shots), and the validator post-selection vs. blind `argmin(E_ising)` + MILP repair finding: `10.107 → 6.367`, `-37.0%`).
     - `experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json` (`16A` `3.51×`, `20A` `13.99×`, `24A` `38.80s` `16.78M` amps `1.06 GiB` pool; Dense-MPS `N=20, chi=128` `68.60s` `5.08 GiB` pool).
     - `experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json` (3-seed `N=22` `1.46 ± 0.01s`, `0.68%` CV, `23.67×`; `N=24` `6.50 ± 0.07s`, `1.08%` CV).
   - Surface these cleanly across Overview headline KPIs and Hardware Proof sub-tabs — including an **interactive `ibm_fez` 10Q Validator Post-Selection vs. Blind `argmin(E_ising)` toggle/comparison** so researchers can inspect the exact `-37.0%` mechanism directly instead of reading passive static boxes.
2. **Fix ZNE KPI Mismatch (`Hardware Proof -> ZNE Noise Limits`):**
   - Eliminate the hardcoded string `22.393 raw -> 19.591 Richardson ZNE` in `App.tsx` (currently `L1919`). Compute the KPI card value directly from `VERIFIED_HARDWARE_BENCHMARKS.zneSweep` (`p2q === 0.005` → `22.691 raw → 19.734 Richardson ZNE`) so KPI and table can never diverge again.
3. **Fix `Connect Local FastAPI` False-Green Offline State:**
   - Replace the naive boolean flip (`setDataSource("LIVE_API")`) with a proper connection state (`"disconnected" | "connecting" | "connected" | "error"`):
     - Clicking `Connect Local FastAPI` runs a real health check (`GET http://localhost:8000/api/v1/health` with `AbortController` `2500ms` timeout).
     - On `ERR_CONNECTION_REFUSED` / network error / non-200: remain honestly disconnected (do NOT flip to green `Disconnect Local FastAPI`!), set error state with an explicit, calm, accessible `role="alert"` banner showing the failure reason + exact local start command (`uvicorn api.main:app --port 8000`) + `Retry Connection` button, and keep Playground transparently on the Browser Heuristic Preview.
     - Only flip to green `Connected` / `Disconnect Local FastAPI` after `/api/v1/health` returns `200 OK`.
4. **Wire Real Interactive Detail Panel for Overview Steps 01–04:**
   - Clicking Steps `01`–`04` in *"How PravahaQ Works in 4 Steps"* must reveal a real, high-craft **interactive Stage Inspector panel** directly beneath the 4 cards (with smooth entrance animation, `aria-live="polite"`, concrete input → transformation → output artifact snippet, and a contextual action button jumping to the matching tab — e.g., `Playground`, `Hardware Proof`, or `Quickstart & CLI`). No no-op border-only highlight!
5. **Honest Playground Framing (`Browser Heuristic Preview`):**
   - Clearly label the Playground banner & status pill as **"Browser Heuristic Preview — Run local CLI/Python for exact HUBO/Qiskit/GPU solver"** (with a direct link to the `Quickstart & CLI` tab) so researchers never mistake the TypeScript deterministic preview (`livePhysicsEngine.ts`) for an exact statevector/QPU backend.
6. **Mobile (`390×844`) Tap Targets, `STEP 03` Clipping & Calm 60fps Motion Polish:**
   - Ensure ALL interactive controls on mobile (`390×844`) meet `>= 44px` minimum tap target height (`.pq-nav` tabs, audience toggle, `GitHub` link, Hardware Proof sub-tabs, Copy buttons) with **`0px` horizontal overflow** (`scrollWidth <= innerWidth`).
   - Fix `STEP 03` quickstart code box crowding/clipping its `Copy` button on narrow viewports (clean wrap/scroll container with `min-width: 0` + comfortable padding).
   - Keep the existing warm-paper editorial + deep teal `#0f766e` design system (extract clean subcomponents under `frontend/src/components/` if helpful to keep `App.tsx` maintainable). Add subtle, GPU-composited (`transform`, `opacity`) 60fps transitions & tactile press states wrapped with `@media (prefers-reduced-motion: reduce)` fallbacks.
   - **STRICT ANTI-SLOP BAN:** ZERO purple/violet/indigo hexes (`#6366f1`, `#8b5cf6`, `#a855f7`, `#4f46e5`, `#4338ca`, `#7c3aed`, `bg-indigo-*`, `from-violet-*`, `blur-3xl`), ZERO hype copy (`Unlock`, `Supercharge`, `Revolutionize`, `Seamless`, `Next-gen AI`, `Elevate`, `Game-changer`), ZERO emoji clutter.

### Track 2 Acceptance Criteria (Push ONLY 1 clean commit to `origin/exp/preshare-track2-frontend-vercel-polish`)
- Run `cd frontend && npm ci && npx tsc --noEmit && npm run build` BEFORE committing — MUST exit `0` with `0` errors.
- If Python is available in the sandbox, run `python -m pytest tests/unit/test_batch4_cross_vendor_paper_sync.py -q` — MUST PASS.
- Verify via grep that ZERO forbidden purple/violet/indigo hexes or hype copy appear anywhere in `frontend/src/`.
- **Push ONLY ONCE after build is 100% green** (prevents Vercel WIP failure emails!).
- Write `docs/EXP_PRESHARE_TRACK2_LOG.md` with exact `tsc`/`vite build` output, bundle size, and checklist of every fixed defect.

---

## 4. Universal Hygiene Checklist (BOTH WORKERS)
- Read target files completely before editing; smallest clean diff solving each root cause.
- Strict git authorship: **`Pushkar Kumar` only** — NEVER add `Co-Authored-By:` or AI/agent attribution anywhere.
- Push ONLY to your assigned `exp/preshare-track*` branch (1 clean commit after all checks pass).
