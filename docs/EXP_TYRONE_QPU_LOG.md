# PravahaQ — Experiment Log: Tyrone Benchmark Harness & Live IBM QPU Pipeline

**Branch:** `exp/tyrone-ablation-qpu-pipeline` (branched off `origin/main @ 0398e94`)  
**Date:** 2026-12-07  
**Scope:** Task 2 (Batch 1) — Hardware-calibrated `O(N * 2^N)` noise channel, resume-safe `Tyrone` GPU/96-core benchmark & QEM CLI, and opt-in live `IBMRuntimeHardwareSession` (`SamplerV2`) with `--dry-run` inspector.

---

## 1. Local Verification Summary

### Unit & Integration Test Suite (`python -m pytest -q`)
- **Result:** **37 passed, 1 warning in 2.22s** (all 33 baseline tests + 4 new tests in `tests/unit/test_tyrone_harness_and_ibm_runtime.py`).
- **Lint (`ruff check`):** **0 issues** across all 6 edited/created Python files.
- **Verified Behaviors:**
  1. `apply_hardware_noise_channel` preserves exact probability simplex (`>= 0`, `sum == 1.0` within `1e-12`), reduces identically to `ideal_probs` at zero noise, increases Shannon entropy monotonically across ZNE scale factors `1 -> 3 -> 5`, and runs in `O(N * 2^N)` at `N = 12` without allocating a dense `2^N x 2^N` matrix.
  2. `experiments/run_tyrone_gpu_suite.py --mode smoke` executes end-to-end in **0.289s** (`<15s` budget), writing `runs.jsonl`, `summary.json`, and `tyrone_tables.tex`, and `--resume` skips all 14 completed `run_key`s in **0.008s** with 0 duplicate rows.
  3. `IBMRuntimeHardwareSession(live_hardware=True)` with mocked `QiskitRuntimeService` + `SamplerV2` executes the full compile -> `generate_preset_pass_manager(optimization_level=3)` -> `SamplerV2` -> bitstring extraction path, returns `ExecutionMode.HARDWARE` (`is_fallback=False`, real `job_id`, transpiled 2Q gates & depth), enforces `max_shots_cap`, and leaks zero API token substrings in metadata, `repr()`, or stdout/stderr.

---

## 2. Observed Local `--mode smoke` Output (`/tmp/pravaha_smoke`)

```text
[+] PravahaQ Tyrone Suite (smoke) completed in 0.289s (new=14, skipped=0, total=14)
    Provenance : git=0398e94 (exp/tyrone-ablation-qpu-pipeline) | gpu=CPU-only | backend=auto | dtype=complex128
    Artifacts  : /tmp/pravaha_smoke/runs.jsonl
                 /tmp/pravaha_smoke/summary.json
                 /tmp/pravaha_smoke/tyrone_tables.tex

[+] PravahaQ Tyrone Suite (smoke) completed in 0.008s (new=0, skipped=14, total=14)
```

### Observed Smoke Telemetry Highlights
- **MPS Scaling (`numpy`, `complex128`):**
  - `N=6, chi=4`: `33.70 ms`, `trunc_err=0.00e+00`
  - `N=8, chi=4`: `45.12 ms`, `trunc_err=1.23e-02`
  - `N=8, chi=8`: `47.46 ms`, `trunc_err=0.00e+00`
- **BF-DCQO Scaling (`numpy`, `complex128`):**
  - `N=6`: `4.80 ms` | `N=8`: `7.00 ms`
- **Ablation (`Small-Direct-8Q`, `seed=42`):**
  - `exact_spectral`, `greedy_repair`, `bf_dcqo_iter4`, and `mps_tensor_network` all achieved `100.0%` repaired validity with `F(x) = 7.167`.
- **Hardware Noise + CVaR + ZNE (`NoiseQEM-6Q`, `p_2q=0.010`, `folds=[1, 3, 5]`):**
  - Ideal `<H> = 17.023` -> Raw (`c=1`) `23.967` -> ZNE (`c=0`) `21.136` (mitigating hardware noise drift toward the ideal value).

### Observed Offline IBM QPU `--dry-run` Output (`0` Shots Spent)
- Problem: `IBM-Smoke-2N-3T-1R` (`6` qubits), `129` 1Q gates, `90` post-cancellation IR 2Q gates, `165` routed heavy-hex 2Q gates, depth `94`, `shots_spent = 0`.

---

## 3. Copy-Pasteable `Tyrone` GPU/96-Core & IBM QPU Commands

### A. `Tyrone` Campus GPU Session (4× Tesla T4 + 96-Core Xeon)
After merging both Batch 1 branches into `main`:

```bash
cd ~/PravahaQ && git pull --ff-only && source .venv/bin/activate
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv

# Pin whichever GPU index has the most free VRAM (replace 0 as needed)
CUDA_VISIBLE_DEVICES=0 python -m pytest -q

# 1. Tesla T4 GPU scaling sweep (MPSSimulator N=8..24, chi=8..128 & BFDCQOEngine N=8..18)
CUDA_VISIBLE_DEVICES=0 python experiments/run_tyrone_gpu_suite.py \
  --mode gpu-scaling --backend cupy --dtype complex128 --device 0 --resume

# 2. Full 5-seed multi-scale ablation across 16 bounded Xeon worker processes
CUDA_VISIBLE_DEVICES=0 python experiments/run_tyrone_gpu_suite.py \
  --mode ablation --backend auto --workers 16 --resume

# 3. Hardware-calibrated noise x CVaR x ZNE sweep
CUDA_VISIBLE_DEVICES=0 python experiments/run_tyrone_gpu_suite.py \
  --mode noise-qem --backend cupy --device 0 --resume
```

### B. IBM Quantum Runtime Dry-Run & Shot-Guarded Live Submission
```bash
# Safe default dry-run (0 QPU shots spent — inspects backend queue & calibration):
python experiments/run_ibm_qpu_smoke.py --backend ibm_fez --dry-run

# Live hardware submission ONLY after confirming backend queue & shot budget:
python experiments/run_ibm_qpu_smoke.py \
  --backend ibm_fez --shots 1024 --max-shots-cap 4096 --submit --confirm-live-qpu
```
