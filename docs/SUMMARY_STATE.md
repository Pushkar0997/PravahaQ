# PravahaQ — Summary Engineering State

**Last Synced:** 2026-12-07 20:30 IST (`main @ e0a8361`; `Tyrone` 4× Tesla T4 node bootstrapped & live-verified with `33/33` tests passing in `7.36s` and `cupy-cuda12x==14.2.0` CUDA matmul `5.55 ms` vs `17.80 ms` CPU!)  
**Repo:** `d:\Coding_Work\Quantum_Computing\PravahaQ` (`https://github.com/Pushkar0997/PravahaQ.git`)  
**Next Campus GPU Window:** **2026-12-08 afternoon (IST)** on `Tyrone` (`ssh college-gpu`, 4× Tesla T4 15 GiB VRAM, 96 Xeon Gold 5220R cores, 446 GiB available RAM).  
**Read `AGENTS.md`, `GPU_QPU_BACKLOG.md`, and `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md` first before starting any branch work.**

---

## 1. Current Verified Baseline (`main @ e0a8361`)

| Subsystem | Current Verified State | Key Gap Blocking Real GPU / QPU Benchmarks |
| :--- | :--- | :--- |
| **Core Math & Oracles** | `33/33` pytest PASS (`Tyrone` Python `3.11.18`, `7.36s`). Independent `ScheduleValidator`, MILP min-Hamming repair, exact Pauli-trace AGP, 3-body cyclic `YZZ`, connected covariance, algebraic CX cancellation. | Verified solid; do not regress. |
| **MPS Tensor Network (`mps_simulator.py`)** | Genuine 1D MPS with SVD truncation + norm preservation + fixed `right_envs` einsum (`98de8f9`). | **100% CPU NumPy only** (`import numpy as np`) + unvectorized Python `for _ in range(shots)` loop. Cannot use `Tyrone`'s 4× Tesla T4 GPUs or scale rapidly to `N = 16–32, chi = 64–128`. |
| **BF-DCQO Engine (`bf_dcqo.py`)** | Vectorized CPU NumPy tensor-axis 2-local & 3-local evolution + ideal/shot separation. | **CPU NumPy only**; stalls beyond `N ~ 14–16` locally; no CuPy GPU dispatch for `N = 16–22` T4 statevector sweeps. |
| **Benchmark Harness (`run_full_frontier_benchmarks.py`)** | Honest 3-seed `(42, 108, 256)` ablation + 5-slice shadow mode. | `configs/paper_ablation_matrix.yaml` (5 seeds, 4 scales up to 84V/7Q, depolarizing × CVaR × ZNE sweep) is **not wired to a resume-safe GPU/HPC runner**. `noise_models.py` is only a 32-line uniform mixer. |
| **IBM Quantum Runtime (`ibm_runtime_hardware.py`)** | Honest offline fallback labeling (`ExecutionMode.SHOT_SIMULATION`, `is_fallback=True`). | **No live `QiskitRuntimeService` / `SamplerV2` execution path** even when `IBM_QUANTUM_TOKEN` is configured (`CREDENTIALS_DETECTED_OFFLINE_SIM` stub). |
| **Frontend UI (`frontend/`)** | Redesigned editorial SaaS UI (`e0a8361`) with Plain English/Math toggle, animated SVG cluster routing, Live/Demo separation. | Untouched in Batch 1 (focus is GPU + QPU compute readiness). |

---

## 2. Active Hardware & Compute Pool

- **Tier A (Local Laptop):** Windows, `7.77 GB` RAM, 2-core i3, no GPU → code edits, unit tests, `<2 min` smoke tests only (`python -m pytest -q`).
- **Tier B (`Tyrone` / `ssh college-gpu`):** Ubuntu 20.04.6 LTS, 4× Tesla T4 (15 GiB VRAM, CUDA 13.0), 96 Xeon cores, 446 GiB RAM, `uv` Python `3.11.18` `.venv` with `cupy-cuda12x==14.2.0` pre-installed. **Campus Ethernet only (intermittent holiday access).** Always check `nvidia-smi` and pin `CUDA_VISIBLE_DEVICES=<free_gpu_id>`.
- **Tier C (Real QPUs & Cloud):** IBM Quantum (`qiskit-ibm-runtime==0.52.1`) + Kaggle/Codespaces/CI. Always run `--dry-run` first and get explicit confirmation before submitting live QPU shots.

---

## 3. Active Batch 1 Goal (Ready for 2026-12-08 Afternoon `Tyrone` GPU Window)
Prepare **two 100% disjoint, merge-ready branches** tonight so Lead Reviewer can audit & merge them into `main` before tomorrow afternoon's campus session:
1. **Track 1 (`exp/gpu-tensor-statevector-engine` — Agent 1):** Dual-backend (`numpy` / `cupy`) GPU acceleration + batched shot sampling for `MPSSimulator` and `BFDCQOEngine`.
2. **Track 2 (`exp/tyrone-ablation-qpu-pipeline` — Agent 2):** Resume-safe `Tyrone` GPU/96-core ablation, MPS scaling & realistic noise/CVaR/ZNE benchmark suite + real opt-in `IBMRuntimeHardwareSession` (`SamplerV2`) with `--dry-run` inspector.
