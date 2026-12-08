# PravahaQ — Batch 2 Experiment Log: CI Workflows & Live Tyrone Paper Evidence

**Branch:** `exp/ci-workflows-and-tyrone-paper-figs` (branched off `origin/main @ 34c2c54`)  
**Date:** 2026-12-08  
**Scope:** Task 2 (Batch 2) — Repair all 3 empty (`0`-byte) GitHub Actions workflows, add live-data Figure 9 (`Tyrone` Tesla T4 GPU scaling + hardware-calibrated QEM) to `paper/build_paper_and_figures.py`, and add the evidence-checked `Tyrone` empirical subsection to `paper/main.tex`.

---

## 1. Local Verification Summary

### Unit & Integration Test Suite (`python -m pytest -q`)
- **Result:** **48 passed, 1 warning in 6.28s** (all 45 baseline tests + 3 new tests in `tests/unit/test_paper_and_ci_artifacts.py`).
- **Lint (`ruff check paper/build_paper_and_figures.py tests/unit/test_paper_and_ci_artifacts.py`):** **0 issues** (`All checks passed!`).
- **Paper & Figure Build (`python paper/build_paper_and_figures.py`):**
  - Generated all 9 vector figures + compiled research paper PDF cleanly:
    - `paper/PravahaQ_Frontier_Research_Paper.pdf` (`129 KB`)
    - `paper/figures/fig9_tyrone_t4_gpu_scaling_and_hardware_qem.pdf` (`47 KB`)
    - `paper/figures/fig9_tyrone_t4_gpu_scaling_and_hardware_qem.png` (`306 KB`)
  - Binary `.pdf` and `.png` build outputs were removed after verification so only source `.yml`, `.py`, `.tex`, and `.md` files are committed.

---

## 2. Repaired GitHub Actions Workflows (`.github/workflows/`)

1. **`ci-verification-matrix.yml`:** Runs on `push`/`pull_request` to `main` (`ubuntu-latest`, Python `3.11`), installs `.[dev]`, executes `ruff check src tests experiments`, `python -m pytest -q`, and `run_tyrone_gpu_suite.py --mode smoke` + `--resume` asserting `newly_executed_runs == 0`.
2. **`benchmark-regression-guard.yml`:** Validates committed `experiments/results/tyrone_runs/summary.json` and `high_n_bfdcqo_scaling.json` schema, asserts `100.0%` repaired feasibility across all `20` ablation rows, asserts `N=22` T4 `complex64` speedup `> 5.0x` (live value: `10.41x`), and runs `--mode smoke`.
3. **`latex-paper-compiler.yml`:** Triggers on `paper/**` and `experiments/results/**` changes (plus `workflow_dispatch`), runs `python paper/build_paper_and_figures.py`, asserts non-empty compiled PDF and `fig9` artifacts, and uploads them via `actions/upload-artifact@v4`.

---

## 3. Verified Live Tyrone Metrics Wired into Figure 9 & `paper/main.tex`

- **BF-DCQO Scaling (`N = 8..22`, `high_n_bfdcqo_scaling.json` + `summary.json`):**
  - `N = 16` crossover: `127.80 ms` Tesla T4 `c64` vs `266.85 ms` Xeon CPU (`2.09×` speedup).
  - `N = 22` peak (`4,194,304` amplitudes): `3.32 s` (`3319.24 ms`) Tesla T4 `c64` and `13.70 s` T4 `c128` vs `34.57 s` (`34566.06 ms`) Xeon CPU (**`10.41×`** speedup, `714.0 MiB` VRAM, identical best energy `-18.8434`).
- **1D MPS Small-Matrix SVD Trade-Off (honest discussion):** On sparse 1D chains (`N = 8..24`), truncation error vanishes by `chi = 16`; cuSOLVER kernel-launch overhead makes T4 slower than Xeon CPU (`181.97 ms` CPU vs `881.81 ms` T4 `c64` at `N = 24, chi = 128`).
- **Hardware-Calibrated Noise & ZNE (`summary.json` -> `noise_qem`, ideal `<H> = 17.023`):**
  - `p_2q = 0.001`: Raw `19.540` -> ZNE `17.701` (**`73.1%`** bias reduction); `CVaR_0.25 + ZNE = 11.191`.
  - `p_2q = 0.005`: Raw `22.691` -> ZNE `19.734` (`52.2%` bias reduction).
  - `p_2q = 0.035`: Raw `28.373` -> ZNE `28.894` (`-4.59%`, honest high-noise saturation/overshoot), while `CVaR_0.25 + ZNE` stays at `16.649`.
- **5-Seed Multi-Scale Ablation:** `100.0%` repaired feasibility across all `20/20` `(scale, solver)` rows (`100` runs up to `84V/7Q`).
