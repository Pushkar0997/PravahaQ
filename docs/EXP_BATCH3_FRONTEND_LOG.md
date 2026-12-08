# PravahaQ — Batch 3 Experiment Log: Frontend Verified Hardware Telemetry Panel

**Branch:** `exp/batch3-frontend-verified-hardware-panel` (branched off `origin/main @ 11d7d09`)  
**Date:** 2026-12-08  
**Scope:** Task 2 (Batch 3) — Wire all committed live hardware proof (`IBM Heron r2 ibm_marrakesh` real QPU job `dcbrknco36ts73d685m0` + `Tyrone` Tesla T4 Batch 1+2 scaling, dense-MPS crossover, 5-seed ablation, and ZNE sweep) into the PravahaQ editorial SaaS frontend.

---

## 1. Build & Typecheck Verification

### `cd frontend && npm ci && npx tsc --noEmit && npm run build`
- **`npm ci`:** `69` packages installed cleanly in `3s`.
- **`npx tsc --noEmit`:** **0 TypeScript errors**.
- **`npm run build` (`tsc && vite build`):** **PASS** (`33 modules transformed`, built in `974 ms`):
  - `dist/index.html`: `1.38 kB` (`0.72 kB` gzip)
  - `dist/assets/index-Euo008w_.css`: `17.46 kB` (`3.80 kB` gzip)
  - `dist/assets/index-B6teMTJB.js`: `195.21 kB` (`61.68 kB` gzip)
- **Anti-AI-Slop Verification:** **0 findings** across `frontend/src/data/verifiedHardwareBenchmarks.ts`, `frontend/src/types/engine.ts`, `frontend/src/App.tsx`, and `frontend/src/styles/obsidian-design-system.css` (zero forbidden purple/violet/indigo hexes or Tailwind gradients, zero hype copy, zero emoji clutter).

---

## 2. Artifact Parity Summary (`2026-12-08`)

All numbers in `frontend/src/data/verifiedHardwareBenchmarks.ts` are transcribed verbatim from committed JSON artifacts and clearly badged in the UI as **Verified Offline Artifact · 2026-12-08** (strictly separated from the interactive browser physics sandbox):

1. **Live IBM Heron r2 QPU (`qpu_smoke_least_busy_20261208T080557Z.json`):**
   - Backend: `ibm_marrakesh` (`156` physical qubits), `job_id: "dcbrknco36ts73d685m0"`, `512` shots, `108` transpiled 2Q gates, depth `241`, `22.47s`, `is_fallback: false`.
   - Raw optimal valid bitstring: `"010101"` (`24` counts / `4.69%`), `raw_valid: true`, `F(x) = 7.167322`, `hamming_distance = 0`, plus full top-10 QPU bitstring histogram.
2. **Tyrone Tesla T4 `BF-DCQO` Scaling (`N = 8..26`):**
   - `N = 16` crossover: `127.80 ms` T4 `c64` vs `266.85 ms` CPU (`2.09×`).
   - `N = 22` (`4.19M` amps): `1.62s` T4 `c64` (on-device diagonal) vs `34.57s` CPU (**`21.33×`**).
   - `N = 24` (`16.78M` amps): `6.46s` (`1.33 GiB` pool) | `N = 26` (`67.11M` amps): `29.76s` (`4.25 GiB` pool).
3. **Tyrone Dense-MPS Crossover (`N = 16, chi = 16..128`):**
   - `chi = 16`: `0.21×` (`auto -> CPU`) | `chi = 32`: `0.93×` (`auto -> CPU`) | `chi = 64`: `5.59×` (`auto -> GPU`) | `chi = 128`: **`22.03×`** (`15.15s` T4 `c64` vs `333.79s` CPU, `5.34 GiB` VRAM).
4. **5-Seed Multi-Scale Ablation (`tyrone_runs_batch2/summary.json`):**
   - `100.0%` repaired feasibility across all scales; adjoint `L-BFGS-B` `MultistagePCE` ranks **#1 on `Large-Compressed-48V-6Q`** at `67.720` vs `68.030` greedy, `69.969` SA, and `77.312` random.
5. **Hardware-Calibrated ZNE Sweep (`tyrone_runs/summary.json`):**
   - Ideal `<H> = 17.023`; `73.1%` bias reduction at `p_2q = 0.001` (`19.540 -> 17.701`), `52.2%` at `p_2q = 0.005`, and honest high-noise saturation callout at `p_2q = 0.035` (`28.373 -> 28.894`, `-4.59%`).
