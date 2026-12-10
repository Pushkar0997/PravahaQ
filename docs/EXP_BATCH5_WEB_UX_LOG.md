# Batch 5 — Task 2: Web App Navigation, Progressive Disclosure & Quickstart UX Log

- **Branch:** `exp/batch5-web-navigation-onboarding-ux` (branched from `origin/main` @ `8746953`)
- **Date:** 2026-12-10
- **Exclusively Owned Files Modified / Created:**
  1. `frontend/src/types/engine.ts`
  2. `frontend/src/App.tsx`
  3. `frontend/src/styles/obsidian-design-system.css`
  4. `docs/EXP_BATCH5_WEB_UX_LOG.md`

## 1. UX & Navigation Improvements Delivered
1. **Clean 4-Tab Top Workspace Navigation (`Overview`, `Playground`, `Hardware Proof`, `Quickstart & CLI`):**
   - Added `WorkspaceView` state with URL hash synchronization (`#overview`, `#playground`, `#hardware-proof`, `#quickstart`), `hashchange` listener, and accessible `role="tablist"` / `role="tab"` / `aria-selected` / `aria-current="page"` semantics.
   - Kept the `Plain English` / `Quantum & Math` toggle and `GitHub` link in the topbar, with a compact static navbar below `768px` and zero horizontal overflow at `1440×900` and `390×844`.
2. **`Overview` (Default 10-Second Landing Screen):**
   - Domain-agnostic hero covering Edge-AI, Portfolio, Max-Cut, and custom HUBO optimization.
   - Direct value CTAs: **Explore Verified QPU Proof** (`hardware`), **Try Interactive Playground** (`playground`), and **Run CLI in 60s** (`quickstart`).
   - 4 verified headline KPI cards transcribed directly from `VERIFIED_HARDWARE_BENCHMARKS` (IBM + IQM raw optimal `"010101"`, Dense-MPS `22.03×` & `N=27`, BF-DCQO `21.33×`, ZNE `-73.1%` at `p_2Q=0.001`).
   - 3 **Choose Your Path** cards (Researchers & Physicists, Engineers & Builders, Interactive Exploration) + concise 4-step explainable pipeline.
3. **`Playground` (Progressive Disclosure):**
   - Calm `In-Browser Deterministic Simulator — zero setup required` banner.
   - Displays only the 3 one-click Scenarios (`Balanced Office Load`, `Peak AI Traffic`, `Thermal Overload Stress Test`), Algorithm selector, and Nodes/Tasks sliders by default.
   - Tucks technical controls (Power Modes, Capacity Scale, SDK Target, Hardware Topology, PCE Qubits, Unbalanced Penalty λ1/λ2, CVaR α, 3-Body Cubic toggle) inside a collapsible **Advanced Physics & Penalty Settings** disclosure (`aria-expanded`, collapsed by default).
4. **`Hardware Proof` (4 Verified Sub-Tabs, 100% Verbatim Artifacts):**
   - Preserved all verbatim metrics and job IDs across 4 dedicated sub-tabs: `Cross-Vendor QPUs (IBM + IQM)`, `Tesla T4 GPU (Up to 27Q)`, `5-Seed Ablation`, and `ZNE Noise Limits`.
   - Added a mobile-only horizontal scroll hint (`Swipe table horizontally ->`) above wide tables on `<768px` screens.
5. **`Quickstart & CLI` (Interactive 3-Click Builder + Safe Local Developer Mode):**
   - 3-step install and guided tour cards (`pip install -e ".[dev,quantum]"`, `pravaha-q demo`, `pravaha-q benchmarks && pravaha-q doctor`) with 1-click Copy buttons.
   - Interactive 3-click command builder (`Domain` × `Algorithm` × `SDK`) generating matching `pravaha-q optimize ...` CLI commands and `PravahaClient` Python SDK snippets in real time.
   - Moved the optional **Connect Local FastAPI Backend (`http://localhost:8000`)** toggle into a clearly labeled **Local Developer Mode (Optional)** card and removed it from the top navbar so live Vercel visitors never trigger an accidental red `localhost` error banner.

## 2. Verification Gate (Local — Before Single Commit)
- **`cd frontend && npm ci && npx tsc --noEmit && npm run build`** → **exit `0`**:
  - `33 modules transformed`
  - `dist/index.html 1.38 kB | gzip: 0.72 kB`
  - `dist/assets/index-4tV8uV2H.css 24.51 kB | gzip: 4.82 kB`
  - `dist/assets/index-BTcpKwkW.js 217.67 kB | gzip: 65.97 kB`
  - `built in 910ms`
- **`python3 -m pytest tests/unit/test_batch4_cross_vendor_paper_sync.py -q`** → **`4 passed in 1.67s`**:
  - Verified zero regressions on Fig. 10, `paper/main.tex`, verbatim `verifiedHardwareBenchmarks.ts` parity, and zero forbidden purple/violet/indigo hexes (`#6366f1`, `#8b5cf6`, `#a855f7`, `#4f46e5`, `#4338ca`, `#7c3aed`, `blur-3xl`, `rgba(79, 70, 229`) or hype copy across all frontend files.
