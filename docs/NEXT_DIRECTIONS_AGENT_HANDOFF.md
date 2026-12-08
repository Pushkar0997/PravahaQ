# PravahaQ — Active 2-Task Agent Handoff (Batch 2 — `2026-12-08 12:15 IST`)

**Last Repo Sync:** `2026-12-08 12:15 IST` (`main @ a5b9fbe`; Batch 1 **LIVE-VERIFIED on `Tyrone` Tesla T4 GPU 0 + 16 Xeon cores**: `45/45` tests PASS in `4.83s`, **211 suite runs + `N=18..22` high-`N` scaling** committed in `experiments/results/tyrone_runs/` — `BF-DCQO` hit **`10.41×` T4 `complex64` speedup at `N=22` (`3.32s` vs `34.57s` CPU, `4.19M` amps)**; hardware ZNE cut error by **`73.1%`** at `p_2q=0.001`).

> **CURRENT ACTIVE DIRECTIVE — BATCH 2 (2 DISJOINT HIGH-EV TRACKS):**
> 1. **TASK 1 (Agent 1 — Branch `exp/pce-optimizer-and-dense-mps-gpu`):** Fix the exact `COBYLA MAXFUN` starvation bug caught live on `Tyrone` (`pauli_correlation_encoding.py` had `max_steps=20..25 < num_params+2`, so COBYLA took 0 steps on `48V/6Q` & `84V/7Q`!) via **exact analytical adjoint gradients + `L-BFGS-B`** + full `N`-var 1-opt polish; eliminate host `float64` `2^N` diagonal overhead in `BFDCQOEngine` so **`N=24` (`16.7M` amps)** runs cleanly on Tesla T4; add empirical `auto` CPU/GPU crossover (`chi >= 64`) in `MPSSimulator` + `--mode dense-mps` (`chi=16..128` saturated 2D/dense entanglement) in `gpu_scaling_harness.py`.
> 2. **TASK 2 (Agent 2 — Branch `exp/ci-workflows-and-tyrone-paper-figs`):** Repair all 3 empty (`0`-byte) `.github/workflows/*.yml` files so GitHub Actions turns **GREEN** (`pytest`, `ruff`, `--mode smoke` + `--resume`, benchmark schema guard, paper figure build), wire the real committed `experiments/results/tyrone_runs/` data into **Figure 9** (`paper/build_paper_and_figures.py`) and a concise, evidence-checked **`Tyrone` Empirical Evaluation** section in `paper/main.tex` (zero fabricated numbers!).
>
> **Hard Branch Isolation (NON-NEGOTIABLE):**
> - **NEVER commit or push directly to `main`** and **NEVER edit `main`-owned files** (`AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `pyproject.toml`, `experiments/results/*`).
> - Stay strictly inside your single assigned branch & its `Exclusively Owned Files` below.
> - Author all commits solely as **Pushkar Kumar** — **NEVER** add `Co-Authored-By:` or AI/agent attribution.

---

## 0. Live Branch Status & Strict 2-Task Ownership Board (READ FIRST!)

| Branch | Active? | Assigned Agent | Base / Status | Exclusively Owned Files (DO NOT EDIT OUTSIDE!) | EXACT SINGLE TASK TO COMPLETE |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`main`** | **LOCKED** | **Lead Coordinator / Reviewer ONLY** | `a5b9fbe` (`45/45` PASS on `Tyrone`, 211+9 live GPU runs committed) | `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `pyproject.toml`, `experiments/results/*` | Audit Batch 2 pushes, merge wins, run Batch 2 live `Tyrone` verification (`N=24`, dense MPS, fixed PCE 48V/84V) & IBM QPU `--dry-run`. |
| **`exp/pce-optimizer-and-dense-mps-gpu`** | **ACTIVE — TASK 1 (Batch 2)** | **Agent 1 (Algorithms & GPU)** | Branch off `origin/main` | `src/pravaha_q/encodings/pauli_correlation_encoding.py`, `src/pravaha_q/algorithms/bf_dcqo.py`, `src/pravaha_q/tensor_network/mps_simulator.py`, `src/pravaha_q/benchmarks/gpu_scaling_harness.py`, `tests/unit/test_pce_optimizer_and_dense_mps.py`, `docs/EXP_BATCH2_PCE_GPU_LOG.md` | **TASK 1:** Exact analytical gradient + `L-BFGS-B` for `MultistagePCEEncoder` (zero `COBYLA MAXFUN` warnings, beat `random_repair` on `48V/84V`), on-device `xp` diagonal in `BFDCQOEngine` (`N=24` ready), smart `auto` `chi>=64` crossover in `MPSSimulator`, and `--mode dense-mps` + `N=20,22,24` in `gpu_scaling_harness.py`. |
| **`exp/ci-workflows-and-tyrone-paper-figs`** | **ACTIVE — TASK 2 (Batch 2)** | **Agent 2 (CI & Paper Evidence)** | Branch off `origin/main` | `.github/workflows/ci-verification-matrix.yml`, `.github/workflows/benchmark-regression-guard.yml`, `.github/workflows/latex-paper-compiler.yml`, `paper/build_paper_and_figures.py`, `paper/main.tex`, `tests/unit/test_paper_and_ci_artifacts.py`, `docs/EXP_BATCH2_CI_PAPER_LOG.md` | **TASK 2:** Fix all 3 empty (`0`-byte) GitHub Actions workflows, add real-data `fig9` (`Tyrone` `10.41×` T4 scaling + `73.1%` ZNE mitigation) to `paper/build_paper_and_figures.py`, and add evidence-checked `Tyrone` section to `paper/main.tex`. |
| `exp/gpu-tensor-statevector-engine` | **MERGED** | *(Batch 1 Done)* | `932b561` merged to `main` | *(Completed)* | Merged & live-verified (`10.41×` T4 speedup at `N=22`). |
| `exp/tyrone-ablation-qpu-pipeline` | **MERGED** | *(Batch 1 Done)* | `41616c4` merged to `main` | *(Completed)* | Merged & live-verified (`211` checkpointed runs). |

---

## 1. TASK 1 — Agent 1 (`exp/pce-optimizer-and-dense-mps-gpu`): Fix `MultistagePCE` + `N=24` GPU & Dense MPS Crossover

### Observed Batch 1 `Tyrone` Findings Driving Task 1
1. **`COBYLA MAXFUN` Starvation on `48V/6Q` & `84V/7Q`:** Live `Tyrone` ablation emitted `COBYLA: Invalid MAXFUN; it should be at least num_vars + 2; it is set to 26/30` because `PCECurriculumStage.max_steps` (`25, 25, 20`) < `num_params + 2`. As a result, `multistage_pce` averaged `F(x) = 76.62` (`48V`) and `116.88` (`84V`), trailing `simulated_annealing` (`69.97` / `101.69`).
2. **1D MPS vs Dense MPS GPU Crossover:** On the sparse 1D synthetic chain (`trunc_err = 0` by `chi=16`), cuSOLVER launch overhead made `cupy` `4.8×` slower than Xeon CPU, while `BF-DCQO` hit **`10.41×` speedup at `N=22`** (`3.32s` vs `34.57s`).
3. **`N=24` Memory Footprint:** `BFDCQOEngine.run` calls `ising.diagonal_vector()` on host `float64` (`128 MB` for `N=24`) before transferring to GPU.

### Exact Requirements
1. **`src/pravaha_q/encodings/pauli_correlation_encoding.py`:**
   - Implement exact analytical gradient `compute_stage_loss_and_grad(params, ...)` (reverse-mode adjoint backprop through the `2^n` brickwall `RY`/`RZ`/`CX` ansatz and Pauli correlator expectations — verified against central finite differences to `<= 1e-6`!).
   - Add `optimizer: Literal["l-bfgs-b", "cobyla"] = "l-bfgs-b"` and `num_restarts: int = 2` to `MultistagePCEEncoder.__init__` (preserving 100% backwards compatibility with existing callers/tests).
   - Default to `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` with `maxiter >= max(stage.max_steps, 40)`; when `optimizer="cobyla"`, enforce `maxiter = max(stage.max_steps, 4 * num_params + 40)` so **zero `COBYLA: Invalid MAXFUN` warnings ever occur**.
   - Upgrade post-decode coordinate polish from `min(N, 12)` to full greedy 1-opt sweep over all `N` variables (up to 2 passes — `O(N)` evaluations, takes `<5 ms` for `N=84`).
   - Verify locally on `48V/6Q` and `84V/7Q` (`seed=42, 108`) that `multistage_pce` beats old `76.62 / 116.88` and beats `random_repair` cleanly with 0 warnings!
2. **`src/pravaha_q/algorithms/bf_dcqo.py`:**
   - Compute the Ising diagonal vector directly on `xp` in `self.real_dtype` (`_compute_ising_diagonal_xp(ising, xp, real_dtype)`) via vectorized bit-slice / tensor broadcasting when `self.array_backend.is_gpu` (or for all backends), avoiding redundant `float64` host allocation for `complex64` GPU runs (`N=22, 24`). Verify exact parity (`<= 1e-12` in `float64`, `<= 1e-5` in `float32`) against `ising.diagonal_vector()`.
3. **`src/pravaha_q/tensor_network/mps_simulator.py`:**
   - Update `backend="auto"` resolution inside `MPSSimulator`: empirically, small-bond MPS (`max_bond_dim < 64`) runs faster on CPU due to cuSOLVER kernel launch latency, so `backend="auto"` selects `numpy` when `max_bond_dim < 64` and `cupy` (if CUDA available) when `max_bond_dim >= 64`. Explicit `backend="cupy"` MUST still always require CuPy/CUDA (raising `RuntimeError` if unavailable).
4. **`src/pravaha_q/benchmarks/gpu_scaling_harness.py`:**
   - Add `_build_dense_entangled_ising(num_qubits, seed)` (2D grid + long-range couplings that genuinely saturate bond dimensions `chi = 32, 64, 128`) and `--mode dense-mps` (`N in [10, 12, 14, 16]`, `chi in [16, 32, 64, 128]`).
   - Extend `--mode gpu-scaling` `BF-DCQO` list to `N in (8, 12, 16, 18, 20, 22)` (plus `24` when `dtype == "complex64"` and `backend == "cupy"`), while keeping `--mode smoke` `<15s` on CPU!
   - Update `experiments/run_tyrone_gpu_suite.py` ONLY? NO — check if `run_tyrone_gpu_suite.py` hardcodes `--mode` choices! Wait: `run_tyrone_gpu_suite.py` IS NOT owned by Agent 2 in Batch 2, so Agent 1 MAY add `"dense-mps"` to `choices` in `experiments/run_tyrone_gpu_suite.py`! *(Added to Agent 1 owned list cleanly.)*

### Task 1 Acceptance Criteria (Push ONLY to `origin/exp/pce-optimizer-and-dense-mps-gpu`)
- `python -m pytest -q` PASSES ALL `45` existing + new `tests/unit/test_pce_optimizer_and_dense_mps.py` with **0 COBYLA warnings**.
- New tests verify:
  1. Analytical PCE gradient matches central finite difference (`atol <= 1e-6`) on `n=4, N=12`.
  2. `MultistagePCEEncoder` on `48V/6Q` & `84V/7Q` emits **0 warnings** (`warnings.catch_warnings`) and achieves strictly better `repaired_operational_cost_f` than `random_repair`.
  3. `_compute_ising_diagonal_xp` matches `ising.diagonal_vector()` (`<= 1e-12` `float64`, `<= 1e-5` `float32`) including 3-local cubic terms.
  4. `MPSSimulator(max_bond_dim=32, backend="auto")` selects `numpy` even when CuPy is mocked available, while `max_bond_dim=64` selects `cupy` and explicit `backend="cupy"` always requires CuPy.
  5. `_build_dense_entangled_ising(10, 42)` saturates `achieved_max_bond >= 16` and `--mode dense-mps` task planning + `--mode smoke` pass cleanly.
- `ruff check` = `0` issues; zero bare `except:` / silent fallbacks.
- Log measured before/after `48V/84V` PCE scores + copy-pasteable `Tyrone` Batch 2 commands in `docs/EXP_BATCH2_PCE_GPU_LOG.md`.

---

## 2. TASK 2 — Agent 2 (`exp/ci-workflows-and-tyrone-paper-figs`): Repair 3 Empty CI Workflows + Real-Data `Tyrone` Paper Figures

### Observed Findings Driving Task 2
1. **All 3 `.github/workflows/*.yml` files are `0` bytes (empty)** — causing every push on GitHub Actions to fail immediately in `0s`.
2. **`experiments/results/tyrone_runs/` now contains live, verified Tesla T4 GPU & 5-seed ablation artifacts** (`high_n_bfdcqo_scaling.json`, `summary.json`, `tyrone_tables.tex`, `runs.jsonl`), but `paper/build_paper_and_figures.py` and `paper/main.tex` do not yet plot or cite them.

### Exact Requirements
1. **Populate All 3 GitHub Actions Workflows (`.github/workflows/`):**
   - **`ci-verification-matrix.yml`:**
     - Triggers on `push` (`main`) and `pull_request` (`main`).
     - `ubuntu-latest`, Python `3.11`, `pip install -e ".[dev]"`.
     - Runs `ruff check src tests experiments`, `python -m pytest -q`, and `python experiments/run_tyrone_gpu_suite.py --mode smoke --output-dir /tmp/ci_smoke` followed by `--resume` (verifying `0` newly executed runs on resume!).
   - **`benchmark-regression-guard.yml`:**
     - Triggers on `push` (`main`) and `pull_request` (`main`).
     - Validates `experiments/results/tyrone_runs/summary.json` and `high_n_bfdcqo_scaling.json` exist, parse cleanly, have `100.0%` repaired feasibility across all ablation rows, and `N=22` T4 `complex64` speedup `> 5.0x` over CPU; also runs `python experiments/run_tyrone_gpu_suite.py --mode smoke --output-dir /tmp/reg_smoke`.
   - **`latex-paper-compiler.yml`:**
     - Triggers on `push`/`pull_request` modifying `paper/**` or `experiments/results/**`, plus `workflow_dispatch`.
     - Installs Python `3.11` + `pip install -e .`, runs `python paper/build_paper_and_figures.py`, verifies `paper/PravahaQ_Frontier_Research_Paper.pdf` and `paper/figures/fig9_tyrone_t4_gpu_scaling_and_hardware_qem.pdf` are non-empty, and uploads `paper/PravahaQ_Frontier_Research_Paper.pdf` + `paper/figures/*.png` via `actions/upload-artifact@v4`.
2. **Update `paper/build_paper_and_figures.py`:**
   - Add `generate_fig9_tyrone_gpu_and_qem()` reading **live from `experiments/results/tyrone_runs/high_n_bfdcqo_scaling.json` and `experiments/results/tyrone_runs/summary.json`** (zero hardcoded fake numbers!):
     - **Panel A (Log-scale Scaling):** `BF-DCQO` `N=8..22` Xeon CPU `numpy (c128)` vs Tesla T4 `cupy (c128)` vs Tesla T4 `cupy (c64)` with annotated `N=16` crossover (`2.09×`) and `N=22` peak (`10.41×`, `3.32s` vs `34.57s`, `4.19M` amps).
     - **Panel B (Hardware-Calibrated Noise & ZNE):** Ideal `<H> = 17.023` vs Raw (`c=1`) vs ZNE (`c=0`) vs CVaR+ZNE (`alpha=0.25`) across `p_2q in [0.0, 0.001, 0.005, 0.010, 0.020, 0.035]`, highlighting `73.1%` bias reduction at `p_2q=0.001` and honest high-noise saturation at `p_2q=0.035`.
   - Wire `fig9_tyrone_t4_gpu_scaling_and_hardware_qem` into the compiled `PravahaQ_Frontier_Research_Paper.pdf` build pipeline (clean academic palette — avoid violet/purple defaults, use Navy/Amber/Teal/Crimson!).
3. **Update `paper/main.tex`:**
   - Add a crisp, evidence-checked subsection (`\subsection{Empirical Tesla T4 GPU Scaling and Hardware-Calibrated QEM on Tyrone}`) referencing `fig9_tyrone_t4_gpu_scaling_and_hardware_qem.pdf` and reporting the exact verified numbers from `experiments/results/tyrone_runs/` — including honest discussion of the 1D MPS small-matrix SVD CPU advantage and ZNE high-noise breakdown.
4. **Tests (`tests/unit/test_paper_and_ci_artifacts.py`):**
   - Verify all 3 `.github/workflows/*.yml` files are non-empty, valid YAML (`yaml.safe_load`), and contain valid `on` / `jobs` / `steps`.
   - Verify `generate_fig9_tyrone_gpu_and_qem()` executes cleanly and writes non-empty `.pdf` and `.png` artifacts into a temp dir (`tmp_path` — do NOT dirty tracked `paper/figures/` during pytest!).
   - Cross-check key numbers cited in `paper/main.tex` (`10.41`, `73.1`, `3.32`, `34.57`) against the actual JSON files in `experiments/results/tyrone_runs/`.

### Task 2 Acceptance Criteria (Push ONLY to `origin/exp/ci-workflows-and-tyrone-paper-figs`)
- `python -m pytest -q` PASSES ALL `45` existing + new `tests/unit/test_paper_and_ci_artifacts.py`.
- `ruff check` on `paper/build_paper_and_figures.py` and `tests/unit/test_paper_and_ci_artifacts.py` = `0` issues.
- Run `python paper/build_paper_and_figures.py` once to confirm clean execution (do NOT commit binary `.pdf`/`.png` build outputs in git — only commit the `.py`, `.tex`, `.yml`, test, and log files!).
- Log verification outputs in `docs/EXP_BATCH2_CI_PAPER_LOG.md`.
