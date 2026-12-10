# Batch 4 — Cross-Vendor QPU & GPU Stretch Frontend/Paper Sync Log

**Branch:** `exp/batch4-cross-vendor-frontend-paper-sync`  
**Base:** `origin/main` (`b2c7d72`)  
**Date:** `2026-12-10`

## Scope & Exclusively Owned Files (8/8)
1. `paper/build_paper_and_figures.py`
2. `paper/main.tex`
3. `frontend/src/types/engine.ts`
4. `frontend/src/data/verifiedHardwareBenchmarks.ts`
5. `frontend/src/App.tsx`
6. `frontend/src/styles/obsidian-design-system.css`
7. `tests/unit/test_batch4_cross_vendor_paper_sync.py`
8. `docs/EXP_BATCH4_FRONTEND_PAPER_LOG.md`

## Summary of Changes

### 1. Paper Figures & Manuscript (`paper/build_paper_and_figures.py`, `paper/main.tex`)
- Upgraded `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=None)` (preserving exact function name, signature, and output stem `fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu` for full backward compatibility) to read live from:
  - `experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json` (IBM Heron r2 `ibm_marrakesh`, job `dcbrknco36ts73d685m0`, `512` shots, depth `241`, `108` 2Q gates, `"010101"` `4.7%`)
  - `experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json` (IQM Resonance `garnet`, job `01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, depth `145`, `91` 2Q gates, `"010101"` `#1` mode `9.4%`)
  - `experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json` (`N=27` `BF-DCQO` `63.23s` / `134.22M` amplitudes / `8.50 GiB` pool; `N=16, chi=192` dense-MPS `31.91s` / `trunc_err = 0.4103` / `10.09 GiB` pool)
- Updated `paper/main.tex` with:
  - Cross-vendor superconducting QPU comparison table (`\label{tab:cross_vendor_qpu}`) comparing `ibm_marrakesh` vs `garnet` (`-39.8%` depth, `-15.7%` 2Q gates, both hitting exact raw optimal `"010101"` at `F(x) = 7.167322`, Hamming distance `0`).
  - `N=27` (`63.23s`, `134.22M` amplitudes) and `chi=192` (`31.91s`, `trunc_err = 0.4103`) Tyrone Tesla T4 stretch results.
  - Corrected bibliography citations: **Usuki, R., Arai, D., Okada, K. N., & Fujii, K. (2026), `arXiv:2609.09718`** and **Sciorilli, M., et al. (2025), *Nature Communications* 16, 476** (eliminating the `2609.10665` typo).

### 2. Frontend Verified Hardware Proof Panel (`frontend/src/*`)
- Extended `frontend/src/types/engine.ts` (`VerifiedQpuRun`, nullable CPU baseline on `DenseMpsCrossoverPoint`) and `frontend/src/data/verifiedHardwareBenchmarks.ts` with verbatim IQM Garnet QPU data (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, top-10 bitstrings) and Tyrone stretch rows (`N=27` `63233.2 ms` / `134217728` states / `8704.0 MiB`; `chi=192` `31907.62 ms` / `truncationError: 0.410323` / `10327.09 MiB`).
- Upgraded `frontend/src/App.tsx` and `frontend/src/styles/obsidian-design-system.css` with:
  - Side-by-side **Cross-Vendor Superconducting QPU Comparison** table (`IBM ibm_marrakesh` vs `IQM garnet`) and dual top-10 bitstring distribution bar charts.
  - Updated GPU tab KPIs and tables through `N=27` and `chi=192`.
  - Removed all remaining legacy indigo `rgba(79, 70, 229, ...)` tokens in favor of deep teal (`#0f766e` / `rgba(15, 118, 110, ...)`). Zero forbidden purple/violet/indigo hexes or hype copy.

## Verification Outputs
- `python3 -m pytest -q`: **`66 passed, 1 warning in 8.32s`** (62 baseline + 4 new Batch 4 tests in `tests/unit/test_batch4_cross_vendor_paper_sync.py`).
- `ruff check paper/build_paper_and_figures.py tests/unit/test_batch4_cross_vendor_paper_sync.py`: **`All checks passed!`** (`0` issues).
- `cd frontend && npm ci && npx tsc --noEmit && npm run build`: **Exit `0`** (`33 modules transformed`, `dist/assets/index-DdWvEvx4.css 17.84 kB`, `dist/assets/index-BbYDKQoe.js 198.77 kB`, built in `977ms`).
- `python3 paper/build_paper_and_figures.py`: Generated all 10 vector PDFs/PNGs + `PravahaQ_Frontier_Research_Paper.pdf` cleanly; generated binaries removed prior to commit so git remains strictly source-only.
