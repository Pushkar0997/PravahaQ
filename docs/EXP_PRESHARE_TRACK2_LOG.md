# Track 2 Pre-Share Log — Frontend Data Truth, Bug Fixes & Vercel UX Polish

**Branch:** `exp/preshare-track2-frontend-vercel-polish`
**Base Commit:** `b5a9ef0` (`origin/main`)
**Scope:** Exclusively `frontend/**` and `docs/EXP_PRESHARE_TRACK2_LOG.md`

## 1. Completed Deliverables

1. **Synced `2026-12-10` Committed Artifacts (`frontend/src/types/engine.ts`, `frontend/src/data/verifiedHardwareBenchmarks.ts`, `frontend/src/components/IbmFezPostSelectionWidget.tsx`, `frontend/src/App.tsx`):**
   - Preserved all existing Batch 4 verbatim keys and values (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `dcbrknco36ts73d685m0`, `iqm_smoke_garnet_20261208T083351Z.json`, `batch3_gpu_stretch.json`, `transpiledDepth: 145`, `transpiled2qGates: 91`, `gpuC64Ms: 63233.2`, `statevectorDim: 134217728`, `gpuC64Ms: 31907.62`, `truncationError: 0.410323`, `vramMiB: 10327.09`, `vramMiB: 8704.0`).
   - Added verbatim typed blocks from `qpu_smoke_least_busy_20261210T083928Z.json` (`ibm_fez` 10Q, job `dcd696co4aoc73fh4c60`, `1,024` shots, `188` 2Q gates, depth `328`, `median_2q_error = 0.00268`, `is_fallback = false`, `108/1,024 = 10.55%` raw feasible = `4.15x` enrichment across `25/26` feasible states, exact global optimum `"0101011001"` `F = 6.367322` (`4` shots, `hamming = 0`), #2 `"0101101010"` `F = 7.581103` (`9` shots), and `-37.0%` cost cut `10.107 -> 6.367` vs blind `argmin(E_ising)` `"0101011010"`), `batch5_portfolio_and_mps_stretch_gpu.json` (`16A` `3.51x`, `20A` `13.99x`, `24A` `38.80s` / `16.78M` amps / `1.06 GiB` pool; Dense-MPS `N=20, chi=128` `68.60s` / `5.08 GiB` pool), and `multiseed_t4_variance.json` (`N=22` `1.46 +/- 0.01s`, `0.68%` CV, `23.67x`; `N=24` `6.50 +/- 0.07s`, `1.08%` CV).
   - Built interactive `IbmFezPostSelectionWidget` in `Hardware Proof -> Cross-Vendor QPUs` to toggle between Validator-Filtered Post-Selection (`6.367`, `-37.0%`) and Blind `argmin(E_ising)` + MILP Repair (`10.107`).
   - Surfaced 3-body Markowitz Portfolio HUBO scaling, `N=20 chi=128` Dense-MPS stretch, and 3-seed Tesla T4 variance across Overview headline KPIs and `Hardware Proof -> Tesla T4 GPU`.
2. **Eliminated ZNE KPI Mismatch (`Hardware Proof -> ZNE Noise Limits`):**
   - Removed hardcoded `22.393 raw -> 19.591 Richardson ZNE`; every ZNE KPI card now derives dynamically from `VERIFIED_HARDWARE_BENCHMARKS.zneSweep` (`p_2Q = 0.005` displays `22.691 raw -> 19.734 Richardson ZNE`).
3. **Fixed `Connect Local FastAPI` False-Green Offline State (`frontend/src/App.tsx`):**
   - Replaced boolean flip with `ApiConnectionState` (`"disconnected" | "connecting" | "connected" | "error"`) probing `GET http://localhost:8000/api/v1/health` with a `2500ms` `AbortController` timeout, honest `role="alert"` offline error banner (`uvicorn api.main:app --port 8000` + `Retry Connection`), and green connected state only on HTTP `200`.
4. **Wired Interactive Stage Inspector for Overview Steps 01-04 (`frontend/src/components/PipelineStageInspector.tsx`):**
   - Clicking `STEP 01`-`STEP 04` renders a live `aria-live="polite"` Stage Inspector below the 4 cards with Input -> Transformation -> Verified Output tailored to `Plain English` vs `Quantum & Math`, artifact reference bar, and contextual CTA buttons.
5. **Honest Playground Framing (`frontend/src/App.tsx`):**
   - Labeled Playground explicitly as **Browser Heuristic Preview — Run local CLI/Python for exact HUBO/Qiskit/GPU solver** with a direct jump button to `Quickstart & CLI`.
6. **Mobile (`390x844`) Tap Targets, `STEP 03` Clipping & Calm 60fps Motion (`frontend/src/styles/track2-polish.css`, `frontend/src/main.tsx`):**
   - Enforced `>= 44px` minimum tap targets on `<768px` across nav tabs, audience toggle, GitHub link, Hardware Proof sub-tabs, Copy buttons, and chips with `0px` horizontal overflow.
   - Fixed `STEP 03` `.pq-cmd-line` crowding/clipping via flex wrapping, `min-width: 0`, and scrollable code padding.
   - Added GPU-composited (`transform`, `opacity`) `.pq-panel-enter` transitions and tactile press states with `@media (prefers-reduced-motion: reduce)` fallbacks.

## 2. Verification Results

### TypeScript & Vite Production Build
```text
$ cd frontend && npm ci && npx tsc --noEmit && npm run build
vite v5.4.21 building for production...
36 modules transformed.
dist/index.html                   1.38 kB | gzip:  0.72 kB
dist/assets/index-BurZE2g4.css   31.44 kB | gzip:  5.89 kB
dist/assets/index-57FbPr9y.js   242.12 kB | gzip: 72.61 kB
built in 1.03s
```

### Cross-Vendor & Anti-Slop Unit Test
```text
$ python3 -m pytest tests/unit/test_batch4_cross_vendor_paper_sync.py -q
....                                                                     [100%]
4 passed in 1.61s
```

### Static Grep Audit (`frontend/src/`)
- Forbidden purple/violet/indigo hexes & `blur-3xl`: **0 matches**
- Forbidden hype buzzwords: **0 matches**
- Stale ZNE strings (`22.393|19.591`): **0 matches**
