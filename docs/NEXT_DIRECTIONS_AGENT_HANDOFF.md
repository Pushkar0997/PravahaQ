# PravahaQ — Active 2-Task Agent Handoff (`2026-12-07 20:30 IST`)

**Last Repo Sync:** `2026-12-07 20:30 IST` (`main @ e0a8361`; `Tyrone` 4× Tesla T4 bootstrapped with `uv` + Python `3.11.18` + `cupy-cuda12x==14.2.0`; `33/33` tests PASS in `7.36s`).  
**Target Live Hardware Window:** **Tomorrow afternoon (`2026-12-08 IST`)** on college Ethernet (`Tyrone` — 4× NVIDIA Tesla T4 15 GiB VRAM, 96 Xeon Gold 5220R cores, 446 GiB available RAM) + IBM Quantum Runtime prep.

> **CURRENT ACTIVE DIRECTIVE — 2 LASER-FOCUSED, DISJOINT PRE-GPU TASKS (BATCH 1):**
> 1. **TASK 1 (Agent 1 — Branch `exp/gpu-tensor-statevector-engine`):** Unlock real Tesla T4 GPU compute for PravahaQ by adding a clean dual-backend (`numpy` / `cupy`) dispatch layer (`gpu_backend.py`), GPU-accelerated + batched-sampling `MPSSimulator`, and GPU-accelerated `BFDCQOEngine` — with **zero regression** on CPU and **zero silent mock fallbacks**.
> 2. **TASK 2 (Agent 2 — Branch `exp/tyrone-ablation-qpu-pipeline`):** Build the resume-safe, checkpointing `Tyrone` GPU/96-core benchmark suite (`experiments/run_tyrone_gpu_suite.py` wired to `configs/paper_ablation_matrix.yaml` + realistic depth-scaled hardware noise/CVaR/ZNE sweeps + high-`N`/high-`chi` MPS scaling) AND upgrade `IBMRuntimeHardwareSession` from offline stub to a real opt-in `QiskitRuntimeService` + `SamplerV2` runner with `--dry-run` calibration inspection & shot-budget guard.
>
> **Hard Branch Isolation (NON-NEGOTIABLE):**
> - **NEVER commit or push directly to `main`** and **NEVER edit `main`-owned files** (`AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `pyproject.toml`, `experiments/results/frontier_benchmark_results.json`, `experiments/results/paper_tables.tex`, `paper/*`).
> - Stay strictly inside your single assigned branch & its `Exclusively Owned Files` below.
> - Author all commits solely as **Pushkar Kumar** — **NEVER** add `Co-Authored-By:` or AI/agent attribution.
> - Local laptop guardrail (`7.77 GB` RAM / 2-core i3 / no GPU): run only `<2 min` CPU unit & smoke tests locally (`OMP_NUM_THREADS=2`, `python -m pytest -q`). Never run heavy sweeps locally.

---

## 0. Live Branch Status & Strict 2-Task Ownership Board (READ FIRST!)

| Branch | Active? | Assigned Agent | Base / Status | Exclusively Owned Files (DO NOT EDIT OUTSIDE!) | EXACT SINGLE TASK TO COMPLETE |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`main`** | **LOCKED** | **Lead Coordinator / Reviewer ONLY** | `e0a8361` (`33/33` tests PASS on `Tyrone`) | `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`, `pyproject.toml`, `experiments/results/*`, `paper/*` | Audit both branches, merge clean wins into `main`, run tomorrow afternoon's `Tyrone` GPU batch & record live metrics. |
| **`exp/gpu-tensor-statevector-engine`** | **ACTIVE — TASK 1 (Batch 1)** | **Agent 1 (GPU Engine)** | Branch off `main` | `src/pravaha_q/tensor_network/gpu_backend.py`, `src/pravaha_q/tensor_network/mps_simulator.py`, `src/pravaha_q/algorithms/bf_dcqo.py`, `tests/unit/test_gpu_mps_and_bfdcqo.py`, `docs/EXP_GPU_ENGINE_LOG.md` | **TASK 1:** Add `numpy`/`cupy` array backend (`gpu_backend.py`), GPU + batched-shot-sampling `MPSSimulator`, and GPU-ready `BFDCQOEngine` (`complex128` + `complex64`), preserving exact CPU parity. |
| **`exp/tyrone-ablation-qpu-pipeline`** | **ACTIVE — TASK 2 (Batch 1)** | **Agent 2 (Benchmarks & QPU)** | Branch off `main` | `src/pravaha_q/mitigation/noise_models.py`, `src/pravaha_q/benchmarks/gpu_scaling_harness.py`, `src/pravaha_q/solvers/ibm_runtime_hardware.py`, `experiments/run_tyrone_gpu_suite.py`, `experiments/run_ibm_qpu_smoke.py`, `tests/unit/test_tyrone_harness_and_ibm_runtime.py`, `docs/EXP_TYRONE_QPU_LOG.md` | **TASK 2:** Upgrade `noise_models.py` (depth-scaled 1Q/2Q + readout noise), build resume-safe `Tyrone` GPU/96-core ablation + MPS scaling + QEM sweep CLI (`--mode smoke` `<15s`), and implement real opt-in `IBMRuntimeHardwareSession` (`SamplerV2`) + `--dry-run` CLI. |

---

## 1. TASK 1 — Agent 1 (`exp/gpu-tensor-statevector-engine`): GPU-Accelerated `MPSSimulator` & `BFDCQOEngine`

### Why This Unlocks Tomorrow's `Tyrone` Session
On `Tyrone`, `cupy-cuda12x==14.2.0` is already installed and verified (`Tesla T4` GPU 0: `5.55 ms` vs `17.80 ms` CPU on `2048x2048` matmul), but `src/pravaha_q/tensor_network/mps_simulator.py` and `src/pravaha_q/algorithms/bf_dcqo.py` hardcode CPU `numpy` and sample MPS shots sequentially in Python (`for _ in range(shots)`).

### Exact Requirements
1. **Create `src/pravaha_q/tensor_network/gpu_backend.py`:**
   - Expose `ArrayBackend` dataclass (`xp`, `name: Literal["numpy", "cupy"]`, `device_name: str`, `is_gpu: bool`) and `resolve_array_backend(backend: Literal["auto", "numpy", "cupy"] = "numpy", device_id: int | None = None) -> ArrayBackend`.
   - Helpers: `to_numpy(arr)`, `synchronize(backend)`, `get_gpu_memory_info(backend) -> dict[str, float] | None`.
   - **Strict honesty / zero silent fallback:**
     - `backend="numpy"` always returns NumPy.
     - `backend="cupy"` MUST raise a clear `RuntimeError` if `cupy` is not installed or no CUDA device is accessible — **never silently fall back to NumPy!**
     - `backend="auto"` selects `cupy` only when CuPy imports AND `cp.cuda.runtime.getDeviceCount() > 0`, otherwise cleanly selects `numpy`.
2. **Upgrade `src/pravaha_q/tensor_network/mps_simulator.py`:**
   - Add optional constructor parameters (preserving 100% backwards compatibility with existing callers/tests!):
     - `backend: Literal["auto", "numpy", "cupy"] = "numpy"`
     - `dtype: Literal["complex128", "complex64"] = "complex128"`
     - `sample_batch_size: int = 256`
   - Keep all tensors, gate matrices, `einsum`, and `linalg.svd` resident on `xp` during `evolve_circuit` and `evaluate_pauli_expectation` (avoid host-device round-trips inside gate loops!). Only pull scalar floats (`float(to_numpy(...))`) where required for truncation accounting or final result.
   - **Vectorize `sample_bitstrings` across shots:** Replace the per-shot Python loop with batched conditional chain sampling (`left_vecs` of shape `(B, chi)`, vectorized `einsum` / `matmul` against `t_q` and `right_envs[q + 1]`, batched RNG draw & renormalization). Keep exact `O(shots * N * chi^3)` scaling without `2^N` enumeration, and make sure results match exact statevector Born probabilities!
   - Record `backend_used` and `dtype_used` (or expose via optional metadata / fields without breaking existing `MPSResult` positional/keyword tests — verify `tests/unit/test_mps_and_qem.py` and `tests/unit/test_circuit_ir_mps_and_modes_step5_6.py`!).
3. **Upgrade `src/pravaha_q/algorithms/bf_dcqo.py`:**
   - Add optional `backend: Literal["auto", "numpy", "cupy"] = "numpy"` and `dtype: Literal["complex128", "complex64"] = "complex128"` to `BFDCQOEngine.__init__` (defaults preserve 100% backwards compatibility).
   - Dispatch statevector initialization, `ising.diagonal_vector()` transfer, `apply_single_qubit_rz`, 2-qubit `YZ`/`ZY`, 3-qubit `YZZ` cyclic permutations, expectation values, and magnetizations on `xp` so `N = 14..22` runs directly on Tesla T4 VRAM!
   - Verify exact numerical agreement (`<= 1e-12` for `complex128`, `<= 1e-4` for `complex64`) against existing NumPy reference and `scipy.linalg.expm`.

### Task 1 Acceptance Criteria (Push ONLY to `origin/exp/gpu-tensor-statevector-engine`)
- `python -m pytest -q` PASSES ALL existing 33 tests + new `tests/unit/test_gpu_mps_and_bfdcqo.py`.
- `tests/unit/test_gpu_mps_and_bfdcqo.py` explicitly verifies:
  1. `resolve_array_backend("cupy")` raises `RuntimeError` on CPU-only machine (no silent fallback) and `"auto"` returns `"numpy"` cleanly.
  2. Batched `MPSSimulator.sample_bitstrings` matches exact `contract_to_statevector_for_test` Born distribution on `N = 4` and `N = 6` entangled circuits (L1/TVD well within finite-shot statistical bound) and preserves norm / truncation error monotonicity as `chi` increases.
  3. `complex64` vs `complex128` energy agreement (`<= 1e-4`) on `MPSSimulator` and `BFDCQOEngine`.
  4. `BFDCQOEngine` with explicit `xp` dispatch reproduces identical energies & magnetizations vs baseline on both 2-local and 3-local cubic Ising instances.
  5. Mocked `xp` backend test (injecting a lightweight wrapper over NumPy that asserts arrays never silently drop back to raw NumPy mid-evolution) proving zero host-device thrashing logic bugs before hitting real `Tyrone` CuPy!
- `python C:\Users\Dell\.gemini\config\hooks\anti_slop_check.py <all_edited_files>` = `0` findings.
- Write `docs/EXP_GPU_ENGINE_LOG.md` documenting local CPU speedup of batched sampling, exact test outputs, and the copy-pasteable `Tyrone` T4 GPU verification command (`CUDA_VISIBLE_DEVICES=0 ...`).

---

## 2. TASK 2 — Agent 2 (`exp/tyrone-ablation-qpu-pipeline`): `Tyrone` GPU/96-Core Benchmark Suite + Live IBM QPU Runtime Runner

### Why This Unlocks Tomorrow's `Tyrone` & IBM QPU Sessions
Tomorrow afternoon Pushkar has limited campus time on `Tyrone`. We need a single, crash-proof, resume-safe benchmark CLI that runs `configs/paper_ablation_matrix.yaml` + high-`N`/high-`chi` MPS GPU scaling + realistic hardware-calibrated ZNE/CVaR noise sweeps, plus a real, safe, shot-guarded IBM Quantum Runtime (`SamplerV2`) integration ready for live QPU runs.

### Exact Requirements
1. **Upgrade `src/pravaha_q/mitigation/noise_models.py`:**
   - Keep existing `QPUCalibrationProfile` and `apply_depolarizing_noise_to_probs` intact for backwards compatibility.
   - Add `apply_hardware_noise_channel(ideal_probs: np.ndarray, num_qubits: int, num_1q_gates: int, num_2q_gates: int, profile: QPUCalibrationProfile, zne_scale_factor: float = 1.0, circuit_duration_us: float | None = None) -> np.ndarray`:
     - Models effective circuit fidelity from 1Q/2Q gate depolarizing errors scaled by `zne_scale_factor` (so ZNE folding `1, 3, 5` genuinely increases effective 2Q error count!) + T1/T2 thermal decoherence damping + per-qubit symmetric/asymmetric readout confusion matrix (applied via fast tensor-axis contraction in `O(N * 2^N)` — NEVER building a dense `2^N x 2^N` matrix!).
     - Guarantees output is a valid probability distribution (`>= 0`, sums to `1.0` within `1e-12`), and reduces monotonically to `ideal_probs` when all errors are `0.0`.
2. **Build `src/pravaha_q/benchmarks/gpu_scaling_harness.py` & `experiments/run_tyrone_gpu_suite.py`:**
   - Parse `configs/paper_ablation_matrix.yaml` cleanly (with CLI overrides for `--seeds`, `--scales`, `--mode {smoke,gpu-scaling,ablation,noise-qem,all}`, `--backend {auto,numpy,cupy}`, `--dtype {complex128,complex64}`, `--device 0`, `--workers 4`, `--output-dir`, `--resume`).
   - **Forward-compatible with Task 1 (CRITICAL!):** Inspect `MPSSimulator.__init__` and `BFDCQOEngine.__init__` signatures via `inspect.signature` before passing `backend=` / `dtype=`, so this branch passes 100% standalone AND automatically activates Agent 1's CuPy GPU path as soon as both branches merge into `main`!
   - **4 Modular Suite Modes:**
     - `smoke` (`<15s` on local 7.77 GB RAM laptop): 1 seed, `N=6..8`, `chi in [4, 8]`, tiny noise/ZNE check — verifies the full pipeline end-to-end.
     - `gpu-scaling` (for `Tyrone` Tesla T4): sweeps `N in [8, 12, 16, 20, 24]` × `chi in [8, 16, 32, 64, 128]` for `MPSSimulator` (CPU vs GPU wall-clock, truncation error, achieved bond dim, peak VRAM if CuPy active) + `N in [8, 12, 16, 18]` for `BFDCQOEngine`.
     - `ablation` (for `Tyrone` 96-core Xeon): runs full 5-seed `[42, 108, 256, 512, 1024]` multi-scale ablation from `configs/paper_ablation_matrix.yaml` (using bounded `ProcessPoolExecutor(max_workers=workers)` with `OMP_NUM_THREADS=1` per worker to avoid oversubscription).
     - `noise-qem` (for `Tyrone`): sweeps `noise_sweep_depolarizing_2q` (`error_rates`, `cvar_alphas`, `zne_folds`) from `configs/paper_ablation_matrix.yaml` using `apply_hardware_noise_channel` + `CVaR` + `ZNE` Richardson extrapolation, logging raw vs mitigated operational cost & error reduction.
   - **Resume-Safe Checkpointing:** Write every completed run record immediately as one line in `<output_dir>/runs.jsonl` (keyed by deterministic `run_key`). With `--resume`, skip already-completed `run_key`s and rebuild aggregated `<output_dir>/summary.json` + `<output_dir>/tyrone_tables.tex` at the end. Include full provenance (git commit, Python/NumPy/CuPy versions, GPU model, wall-clock timestamp).
3. **Upgrade `src/pravaha_q/solvers/ibm_runtime_hardware.py` & create `experiments/run_ibm_qpu_smoke.py`:**
   - Add `live_hardware: bool = False`, `channel: str = "ibm_quantum_platform"`, `instance: str | None = None`, and `max_shots_cap: int = 4096` to `IBMRuntimeHardwareSession.__init__` (preserving 100% backwards compatibility with all existing tests when `live_hardware=False`!).
   - Implement `inspect_backend() -> dict[str, Any]` (connects via `qiskit_ibm_runtime.QiskitRuntimeService`, fetches backend name, num_qubits, pending_jobs queue length, median 2Q error if available — **zero shots consumed!**).
   - When `live_hardware=True` and credentials are configured:
     - Enforce `self.shots <= self.max_shots_cap` (raise `ValueError` if exceeded).
     - Compile canonical `QuantumCircuitIR` via `compile_paulihedral_schedule` -> `circuit_ir_to_qiskit`, attach measurements (`qc.measure_all()`), transpile with `qiskit.transpiler.preset_passmanagers.generate_preset_pass_manager(optimization_level=3, backend=backend)`.
     - Execute via `qiskit_ibm_runtime.SamplerV2(mode=backend)`, extract real bitstring counts (`pub_result.join_data().get_counts()` or register counts), evaluate exact Ising energies, and return `SolverResult` with `execution_mode=ExecutionMode.HARDWARE`, `is_fallback=False`, real `job_id`, transpiled 2Q gate count & depth!
     - Never print or log `api_token` anywhere!
   - Create `experiments/run_ibm_qpu_smoke.py`:
     - Loads `.env` via `python-dotenv` if present.
     - `--dry-run` (DEFAULT): inspects backend availability, queue depth, compiles a small 6Q/8Q coupled instance, prints transpiled 2Q depth & estimated shot budget, and exits with **0 QPU shots spent**.
     - `--submit --confirm-live-qpu`: requires BOTH flags to submit a real job, saves raw JSON artifact (`job_id`, counts, energy, validator verdict) into `experiments/results/qpu_runs/`.

### Task 2 Acceptance Criteria (Push ONLY to `origin/exp/tyrone-ablation-qpu-pipeline`)
- `python -m pytest -q` PASSES ALL existing 33 tests + new `tests/unit/test_tyrone_harness_and_ibm_runtime.py`.
- `tests/unit/test_tyrone_harness_and_ibm_runtime.py` explicitly verifies:
  1. `apply_hardware_noise_channel` preserves valid probability simplex (`sum == 1, >= 0`), reduces to `ideal_probs` at zero noise, increases entropy monotonically with `zne_scale_factor` (`1 -> 3 -> 5`), and scales cleanly in `O(N * 2^N)` without allocating `2^N x 2^N`.
  2. `run_tyrone_gpu_suite.py --mode smoke` runs cleanly in `<15s`, writes valid `runs.jsonl`, `summary.json`, and `tyrone_tables.tex`, and `--resume` skips already-completed `run_key`s without duplicating rows!
  3. `IBMRuntimeHardwareSession(live_hardware=True)` with mocked `QiskitRuntimeService` + `SamplerV2` executes the full transpile -> submit -> bitstring extraction path, sets `execution_mode=ExecutionMode.HARDWARE` + `is_fallback=False` + `job_id`, enforces `max_shots_cap`, and never leaks `api_token` into `SolverResult.metadata` or logs.
- `python C:\Users\Dell\.gemini\config\hooks\anti_slop_check.py <all_edited_files>` = `0` findings.
- Write `docs/EXP_TYRONE_QPU_LOG.md` documenting the local `--mode smoke` observed output + the exact copy-pasteable `Tyrone` afternoon commands and `--dry-run` IBM QPU command.
