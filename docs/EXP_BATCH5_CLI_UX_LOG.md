# Batch 5 — TASK 1 Verification Log (Zero-Friction CLI Onboarding & UX)

- **Branch:** `exp/batch5-cli-onboarding-ux` (branched from `origin/main` @ `8746953`)
- **Author:** Pushkar Kumar
- **Scope (3 Exclusively Owned Files):**
  1. `src/pravaha_q/cli.py` (updated)
  2. `tests/unit/test_batch5_cli_onboarding_ux.py` (new)
  3. `docs/EXP_BATCH5_CLI_UX_LOG.md` (new)

---

## 1. Summary of CLI Onboarding & DX Upgrades

1. **Friendly No-Arg Entry (`pravaha-q`):**
   - Prints a concise welcome and 5-command copy-pasteable quickstart card (`demo`, `benchmarks`, `doctor`, `optimize --domain portfolio`, `compile --target openqasm3`) and exits `0`.
2. **Guided Demo (`pravaha-q demo [--seed 42]`):**
   - Fast (`~31 ms`) deterministic 2-part tour:
     - Part 1: 6-qubit Coupled Edge-AI & Microgrid (`2N, 3T, 1R`) via native `BF-DCQO` hitting exact optimal `"010101"` (`is_feasible=True`, `F(x) = 7.167322`, `hamming_distance=0`).
     - Part 2: 6-asset Markowitz Portfolio Optimization (`budget_k = 3`) with slack-free unbalanced penalty and 3-body cubic sector triad.
   - Prints 3 concrete "Try Next" commands (`benchmarks`, `compile`, `optimize --domain maxcut`).
3. **Verified Benchmarks (`pravaha-q benchmarks [--json] [--results-dir PATH]`):**
   - Reads live from committed JSON artifacts under `experiments/results/` (`qpu_smoke_least_busy_20261208T080557Z.json`, `iqm_smoke_garnet_20261208T083351Z.json`, `tyrone_runs_batch2/summary.json`, `bfdcqo_n24_gpu.json`, `bfdcqo_n26_gpu.json`, `batch3_gpu_stretch.json`).
   - Renders clean aligned terminal tables (or structured JSON with `--json`) for Cross-Vendor QPUs (IBM `ibm_marrakesh` vs. IQM `garnet`) and Tyrone Tesla T4 GPU scaling (`N=22..27`, Dense-MPS `chi=128` & `chi=192`).
   - Handles missing `experiments/results/` directory gracefully with an actionable hint and zero bare `except:`.
4. **Environment Diagnostics (`pravaha-q doctor [--json]`):**
   - Reports Python version, platform, installed quantum/GPU SDK versions (`numpy`, `scipy`, `qiskit`, `pennylane`, `cirq`, `qiskit_ibm_runtime`, `cupy` + safe CUDA device probe), and QPU credential **presence only** (`IBM_QUANTUM_TOKEN`, `IQM_API_Key`/`IQM_TOKEN` -> `configured` / `not set`). Never prints any token/secret value.
5. **Grouped `--help` & Actionable Errors:**
   - Added `argparse.RawDescriptionHelpFormatter` with copy-pasteable `Examples:` epilogs on top-level, `optimize`, `compile`, `demo`, `benchmarks`, and `doctor`.
   - Grouped `optimize` arguments into `Problem Selection`, `Solver & Compression`, and `Mitigation & Output`.
   - Added actionable error messages: `--domain json` missing `--input-json` (or missing file) prints a minimal valid 3-body HUBO JSON schema; undersized `--qubits` with `--algorithm pce` prints the exact minimum `--qubits` required.
   - Preserved 100% backward compatibility with all Batch 4 `optimize` and `compile` flags and tests.

---

## 2. Verification Gate Results

### Pytest (`python3 -m pytest -q`)
```text
78 passed, 1 warning in 13.11s
```
- All 72 pre-existing tests + 6 new Batch 5 tests pass (`0` COBYLA warnings; only warning is upstream `fastapi.testclient` `StarletteDeprecationWarning`).

### Ruff (`python3 -m ruff check src/pravaha_q/cli.py tests/unit/test_batch5_cli_onboarding_ux.py`)
```text
All checks passed!
```

### Hygiene & Secret Safety Audit
- `0` bare `except:` blocks across all edited/created files.
- `0` `TODO`, `FIXME`, or `NotImplementedError` tokens.
- `test_cli_doctor_text_json_and_zero_secret_leakage` verified via `monkeypatch.setenv` that fake `IBM_QUANTUM_TOKEN` and `IQM_API_Key` values never appear in stdout or stderr in either text or `--json` mode.

---

## 3. Observed CLI Outputs

### `pravaha-q demo`
```text
==========================================================================
  PravahaQ Guided Demo (seed=42 | total=31.0 ms)
==========================================================================
[Part 1/2] Coupled Edge-AI & Microgrid Dispatch (6Q BF-DCQO, native)
  Problem          : PravahaQ-2N-3T-1P-Seed42 (6 binary vars, 0 slack qubits)
  Optimal Bitstring: 010101 (repaired: 010101)
  Feasibility      : is_feasible=True, hamming_distance=0
  Operational Cost : F(x) = 7.167322 (Ising E = 9.386137)
--------------------------------------------------------------------------
[Part 2/2] Markowitz Portfolio Optimization + 3-Body Sector Triad (6Q BF-DCQO)
  Assets / Budget  : 6 assets, cardinality cap K <= 3 (slack-free penalty)
  Best Bitstring   : 100001 -> selected_assets=[0, 5] (valid=True)
  Return / Risk    : E[R]=0.4349, Var=0.1444, Cubic=0.0000, Obj=-0.3627
--------------------------------------------------------------------------
Try Next:
  1. pravaha-q benchmarks
  2. pravaha-q compile --nodes 2 --tasks 3 --target openqasm3 --topology heavy_hex
  3. pravaha-q optimize --domain maxcut --nodes 6 --algorithm bf_dcqo --sdk native
==========================================================================
```

### `pravaha-q benchmarks`
```text
================================================================================================
  PravahaQ Verified Benchmarks (Loaded Live from experiments/results/)
================================================================================================

1. Cross-Vendor Superconducting QPUs (6-Qubit Coupled HUBO)
  Backend              Job ID                                 Shots   2Q/Dep         Opt Share       F(x)
  ----------------------------------------------------------------------------------------------
  ibm_marrakesh (IBM)  dcbrknco36ts73d685m0                     512  108/241     24/512 (4.7%)   7.167322
  garnet (IQM)         01a254c8-8f80-724c-b84c-0c87d9f11e2e     256   91/145  24/256 (9.4%) #1   7.167322

2. NVIDIA Tesla T4 GPU Scaling (Tyrone: cupy/complex64 vs. Xeon numpy/complex128)
  Engine      Scale           State / Accuracy     CPU (s)   GPU (s)   Speedup  Pool (MB)
  ----------------------------------------------------------------------------------------------
  BF-DCQO     N=22            4,194,304 amps         34.57      1.62    21.33x      272.0
  BF-DCQO     N=24            16,777,216 amps           --      6.46        --     1360.0
  BF-DCQO     N=26            67,108,864 amps           --     29.76        --     4352.0
  BF-DCQO     N=27            134,217,728 amps          --     63.23        --     8704.0
  Dense-MPS   N=16, chi=128   trunc=1.0426          333.79     15.15    22.03x     5470.8
  Dense-MPS   N=16, chi=192   trunc=0.4103              --     31.91        --    10327.1
================================================================================================
```

### `pravaha-q doctor`
```text
==========================================================================
  PravahaQ Environment Doctor
==========================================================================
  Python   : 3.11.2
  Platform : Linux-6.12.105+-x86_64-with-glibc2.36

Installed Packages:
  numpy                  : v2.1.3
  scipy                  : v1.15.2
  qiskit                 : not installed
  pennylane              : not installed
  cirq                   : not installed
  qiskit_ibm_runtime     : not installed
  cupy                   : not installed

Live QPU Credentials (presence only -- values are never printed):
  IBM_QUANTUM_TOKEN      : not set
  IQM_TOKEN_OR_API_KEY   : not set

Readiness Summary:
  Local Simulators       : ready
  GPU Acceleration       : cpu-only (cupy/CUDA not active)
  Live QPU Credentials   : IBM=not set, IQM=not set
==========================================================================
```
