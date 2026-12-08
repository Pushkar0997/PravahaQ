# PravahaQ — Summary Engineering State

**Last Synced:** 2026-12-08 14:04 IST (**CROSS-VENDOR LIVE REAL-QPU PROOF COMPLETE** — BOTH **156Q IBM Heron r2 `ibm_marrakesh`** (`dcbrknco36ts73d685m0`, `512` shots, depth `241`) AND **20Q IQM Resonance `garnet`** (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, depth `145`) hit exact global optimum **`"010101"` (`F=7.167322`, `is_valid=true`, `hamming=0`, `#1` mode on IQM Garnet at `9.4%`)**!; **`Tyrone` Tesla T4** verified **`N=27` (`134.2M` states in `63.2s`)**, **`chi=192` dense-MPS (`31.9s`)**, **`22.03×` dense-MPS (`chi=128`)**, **`21.33×` `BF-DCQO` (`N=22`)**, `#1 48V` adjoint PCE (`67.720`); `62/62` pytest PASS, `vite build` clean, 0 anti-slop findings, ALL 3 CI workflows GREEN!)  
**Repo:** `d:\Coding_Work\Quantum_Computing\PravahaQ` (`https://github.com/Pushkar0997/PravahaQ.git`)  
**Next Campus GPU Window:** **2026-12-08 afternoon (IST)** on `Tyrone` (`ssh college-gpu`, 4× Tesla T4 15 GiB VRAM, 96 Xeon Gold 5220R cores, 446 GiB available RAM).  
**Read `AGENTS.md`, `GPU_QPU_BACKLOG.md`, and `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md` first before starting any branch work.**

---

## 1. Current Verified Baseline (`main` — Batch 1 Merged & Ready for `Tyrone`)

| Subsystem | Current Verified State | Next Validation Target |
| :--- | :--- | :--- |
| **Core Math & Oracles** | `45/45` pytest PASS (`33` core + `7` GPU engine + `5` Tyrone/QPU harness). Independent `ScheduleValidator`, MILP min-Hamming repair, exact Pauli-trace AGP, 3-body cyclic `YZZ`, connected covariance, algebraic CX cancellation. | Verified solid; do not regress. |
| **MPS Tensor Network (`gpu_backend.py`, `mps_simulator.py`)** | Dual-backend `numpy`/`cupy` dispatch (zero silent fallback), `complex128`/`complex64`, GPU-resident SVD/einsum, vectorized batched shot sampling (**9.3×–29.2× CPU speedup**, exact histogram match). | Live Tesla T4 GPU scaling sweep (`N=8..24, chi=8..128`) on `Tyrone` tomorrow afternoon. |
| **BF-DCQO Engine (`bf_dcqo.py`)** | Dual-backend `numpy`/`cupy` tensor-axis 1Q/2Q/3Q cyclic-`YZZ` evolution (`<= 1e-12` `complex128`, `<= 1e-4` `complex64`), strict `_StrictMockXP` residency verified. | Live Tesla T4 GPU statevector sweep (`N=8..18`) on `Tyrone` tomorrow afternoon. |
| **Benchmark & Noise Harness (`gpu_scaling_harness.py`, `noise_models.py`, `run_tyrone_gpu_suite.py`)** | Resume-safe JSONL checkpointing (`runs.jsonl`, `summary.json`, `tyrone_tables.tex`), CUDA stream-synchronized timings, `O(N * 2^N)` depth-scaled 1Q/2Q + T1/T2 + readout noise channel, `--mode smoke` in `0.37s` / `--resume` in `0.15s`. | Execute Batch 1A (`gpu-scaling`) & Batch 1B (`ablation` + `noise-qem`) on `Tyrone`. |
| **IBM Quantum Runtime (`ibm_runtime_hardware.py`, `run_ibm_qpu_smoke.py`)** | Opt-in `live_hardware=True` `QiskitRuntimeService` + `generate_preset_pass_manager(optimization_level=3)` + `SamplerV2`, single-register `qc.measure(range(n), range(n))`, little-to-big-endian bitstring decoding, `max_shots_cap` guard, `--dry-run` (0 shots) default. | Run `--dry-run` against live `.env` credentials before authorizing first real IBM QPU submission. |
| **Frontend UI (`frontend/`)** | Redesigned editorial SaaS UI (`e0a8361`) with Plain English/Math toggle, animated SVG cluster routing, Live/Demo separation. | Wire real `Tyrone` + QPU benchmark results after Batch 1 runs finish. |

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
