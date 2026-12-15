# Track 1 Verification Log — Paper, Data Truth, CLI & API

- **Branch:** `exp/preshare-track1-truth-paper-cli-api`
- **Base:** `origin/main` (`b5a9ef0fb966a077db2f977c4b0fdaed07c5949a`)
- **Author:** Pushkar Kumar

## Summary of Changes (12 Owned Files)

1. `paper/build_paper_and_figures.py` — Purged all hardcoded synthetic figure arrays (`0.946`, `0.924`, `-23.148`, `0.992, 0.988`, etc.) and replaced Figs 5, 7, and 8 with 100% live-JSON-driven empirical plots:
   - Fig 5 (`fig5_multiseed_operational_cost_ablation`): `frontier_benchmark_results.json` 3-seed local ablation + `tyrone_runs_batch2/summary.json` 5-seed `48V/6Q` and `84V/7Q` ablation.
   - Fig 7 (`fig7_portfolio_hubo_mps_n20_and_t4_variance`): `batch5_portfolio_and_mps_stretch_gpu.json` (`16A`/`20A`/`24A` 3-body Markowitz Portfolio HUBO GPU + `N=20, chi=128` Dense-MPS) and `multiseed_t4_variance.json` (`N=18..24`, `N=22` `1.46 +/- 0.01s`, `0.68%` CV, `23.67x` vs Xeon `34.57s`; `N=24` `6.50 +/- 0.07s`, `1.08%` CV).
   - Fig 8 (`fig8_ibm_fez_10q_enrichment_and_postselection`): `qpu_smoke_least_busy_20261210T083928Z.json` live 10Q `ibm_fez` (`dcd696co4aoc73fh4c60`) `4.15x` feasibility enrichment (`108/1,024 = 10.55%` vs `26/1,024 = 2.54%`) and `-37.0%` operational cost reduction (`10.107 -> 6.367`) from validator-filtered post-selection vs. blind `argmin(E_ising)` + MILP repair.
   - Preserved backward-compatible `generate_fig9_tyrone_gpu_and_qem(output_dir=...)` and `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=...)`.
2. `experiments/run_full_frontier_benchmarks.py` — Added `_escape_latex_text()` to escape `_`, `&`, `%`, `#`, `\` in LaTeX table text cells and wrapped `execution_mode` in `\texttt{...}` with escaped underscores so `pdflatex` compiles without math-mode errors.
3. `experiments/results/frontier_benchmark_results.json` — Recomputed live via `python3 experiments/run_full_frontier_benchmarks.py`.
4. `experiments/results/paper_tables.tex` — Recomputed truthful 7-row multi-seed ablation table with zero unescaped `_` in text cells and zero stale `-23.148` rows.
5. `paper/main.tex` — Removed unsourced claims (`20--35%`, `<450 ms`, `AR >= 0.985`, `8.75x--50x`, `AR > 0.94`) and unused `\usepackage{multirow}`, synced all `2026-12-10` live artifacts (`ibm_fez` 10Q `dcd696co4aoc73fh4c60`, `4.15x`, `-37.0%`, `24A` Portfolio `38.80s`, `N=20, chi=128` MPS `68.60s`, 3-seed `N=22` `23.67x`, `N=24` `6.50 +/- 0.07s`), and aligned all `\includegraphics` references with the live figure generator.
6. `README.md` — Synced `2026-12-10` live hardware evidence tables, documented `pravaha-q demo`, `pravaha-q benchmarks`, and `pravaha-q doctor` in the 60-Second Quickstart, and renamed *12 Interactive Notebooks* to **12 Executable Quick-Demo Notebooks**.
7. `src/pravaha_q/cli.py` — Updated `pravaha-q benchmarks` (text + `--json`) to surface `qpu_smoke_least_busy_20261210T083928Z.json`, `batch5_portfolio_and_mps_stretch_gpu.json`, and `multiseed_t4_variance.json` (using exact unrounded Xeon `N=22` baseline `34566.06 ms` -> `23.67x`), and fixed `pravaha-q doctor` so missing package metadata prints `installed` rather than `vinstalled`.
8. `api/main.py` — Replaced wildcard `allow_origins=["*"]` + `allow_credentials=True` with explicit `DEFAULT_CORS_ORIGINS` (`localhost:5173`, `127.0.0.1:5173`, `localhost:4173`, `127.0.0.1:4173`, `https://pravaha-q.vercel.app`, extendable via `PRAVAHA_CORS_ORIGINS`) and `allow_credentials=False`.
9. `tests/unit/test_paper_and_ci_artifacts.py` — Added regression tests for `paper_tables.tex` escaping & truthfulness, `paper/main.tex` `2026-12-10` metrics & purged claims, `paper/build_paper_and_figures.py` purged constants & live Figs 5/7/8 generation, and `api/main.py` CORS security.
10. `tests/unit/test_batch4_cross_vendor_paper_sync.py` — Preserved all existing Batch 4 frontend assertions intact and added README `2026-12-10` sync & honest notebook label verification.
11. `tests/unit/test_batch5_cli_onboarding_ux.py` — Added assertions for `2026-12-10` artifacts in `pravaha-q benchmarks` (text + `--json`) and verified `pravaha-q doctor` never outputs `vinstalled`.
12. `docs/EXP_PRESHARE_TRACK1_LOG.md` — This verification log.

## Exact Verification Outputs

### 1. Full Test Suite (`python3 -m pytest -q`)

```text
85 passed, 1 warning in 10.95s
```

- Failures: `0`
- COBYLA warnings: `0` (only upstream `StarletteDeprecationWarning` from `fastapi/testclient.py`)

### 2. Static Lint (`ruff check`)

```text
ruff check paper/build_paper_and_figures.py experiments/run_full_frontier_benchmarks.py src/pravaha_q/cli.py api/main.py tests/unit/test_paper_and_ci_artifacts.py tests/unit/test_batch4_cross_vendor_paper_sync.py tests/unit/test_batch5_cli_onboarding_ux.py
All checks passed!
```

### 3. Live Paper Figure Builder & LaTeX Compilation

```text
[*] PravahaQ v0.1.0 — Generating 10 publication vector figures & research paper PDF...
[+] Successfully generated 10 vector figures in: paper/figures
[+] Successfully compiled research paper PDF  : paper/PravahaQ_Frontier_Research_Paper.pdf
```

2-pass `pdflatex -interaction=nonstopmode -halt-on-error main.tex`:

```text
Output written on main.pdf (8 pages, 672965 bytes).
```

All generated binary `.png`/`.pdf` and LaTeX auxiliary files under `paper/` were removed prior to commit so zero generated binaries are staged or committed.

### 4. CLI Spot Checks

`pravaha-q benchmarks`:

```text
1. Cross-Vendor Superconducting QPUs (6Q & 10Q Coupled HUBO)
  ibm_marrakesh (6Q)   dcbrknco36ts73d685m0                     512  108/241     24/512 (4.7%)   7.167322
  garnet (6Q)          01a254c8-8f80-724c-b84c-0c87d9f11e2e     256   91/145  24/256 (9.4%) #1   7.167322
  ibm_fez (10Q)        dcd696co4aoc73fh4c60                    1024  188/328  108/1024 (4.15x)   6.367322

2. NVIDIA Tesla T4 GPU Scaling (Tyrone: cupy/complex64 vs. Xeon numpy/complex128)
  Dense-MPS   N=20, chi=128   trunc=1.7026              --     68.60        --     5201.9

3. 3-Body Markowitz Portfolio HUBO GPU Scaling (Tesla T4, Slack-Free Budget)
  16A (K=8)           5         65,536      2.73      0.78     3.51x        4.2
  20A (K=10)          6      1,048,576     38.36      2.74    13.99x       68.0
  24A (K=12)          8     16,777,216        --     38.80        --     1088.0

4. 3-Seed Tesla T4 BF-DCQO Runtime Stability (Seeds: 42, 108, 256)
  N=22            4,194,304      1.46 +/- 0.01     0.68%     23.67x
  N=24           16,777,216      6.50 +/- 0.07     1.08%         --
```

`pravaha-q doctor`:

```text
  numpy                  : v2.1.3
  scipy                  : v1.15.2
  Local Simulators       : ready
  GPU Acceleration       : cpu-only (cupy/CUDA not active)
  Live QPU Credentials   : IBM=not set, IQM=not set
```

### 5. Scope & Hygiene Checks

- `git diff --name-only origin/main` + untracked `docs/EXP_PRESHARE_TRACK1_LOG.md`: strictly matches the 12 exclusively owned files.
- Bare `except:` count: `0`
- `TODO`/`FIXME`/`NotImplementedError` count: `0`
- `Co-Authored-By:` or third-party attribution count: `0`
