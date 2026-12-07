# PravahaQ — Real GPU (`Tyrone`) & QPU Validation Backlog

> **Purpose:** Queue heavy GPU benchmarks (for campus visits to `Tyrone` via `ssh college-gpu`) and real QPU experiments (IBM Quantum / other backends) so off-campus development never stalls and hardware time is spent efficiently in batches.

## How to Use
- **Off-campus:** Add items under **Pending GPU Queue** or **Pending QPU Queue** with the exact script/command, parameters, and what metric/artifact it should produce.
- **On-campus (`Tyrone`):** Run `nvidia-smi` first, pin a free GPU (`CUDA_VISIBLE_DEVICES=<id>`), execute items in order, and move completed items to **Completed Runs** with date + observed results.
- **Safety:** Never commit `.env` tokens, SSH credentials, or raw private IPs here.

---

## Pending GPU Queue (`Tyrone` — 4× Tesla T4, 96-core Xeon, 446 GiB RAM)

> **Scheduled Campus Window:** **2026-12-08 afternoon (IST)** — Execute after Lead Coordinator merges Batch 1 branches (`exp/gpu-tensor-statevector-engine` + `exp/tyrone-ablation-qpu-pipeline`) into `main`.

- [ ] **Batch 1A — Verify GPU MPS & BF-DCQO Parity + Speedup on Tesla T4**
  - **Goal:** Pull merged `main` on `Tyrone`, confirm `33+` tests pass with live CuPy backend, and measure CPU vs Tesla T4 GPU speedup on `MPSSimulator` (`N=8..24, chi=8..128`) & `BFDCQOEngine` (`N=8..18`).
  - **Commands (on `Tyrone`):**
    ```bash
    cd ~/PravahaQ && git pull --ff-only && source .venv/bin/activate
    nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
    # Replace 0 below with whichever GPU has maximum free VRAM
    CUDA_VISIBLE_DEVICES=0 python -m pytest -q
    CUDA_VISIBLE_DEVICES=0 python experiments/run_tyrone_gpu_suite.py --mode gpu-scaling --backend cupy --device 0 --resume
    ```
  - **Expected Output:** `experiments/results/tyrone_runs/runs.jsonl`, `summary.json`, and `tyrone_tables.tex` with real T4 vs CPU timings, truncation errors, and VRAM telemetry.

- [ ] **Batch 1B — Full 5-Seed Multi-Scale Ablation + Hardware Noise/CVaR/ZNE Sweep**
  - **Goal:** Run full `configs/paper_ablation_matrix.yaml` (`5` seeds × `4` scales up to `84V/7Q` + depolarizing × CVaR × ZNE matrix) using `Tyrone`'s 96 Xeon cores + Tesla T4.
  - **Commands (on `Tyrone`):**
    ```bash
    CUDA_VISIBLE_DEVICES=0 python experiments/run_tyrone_gpu_suite.py --mode ablation --workers 16 --resume
    CUDA_VISIBLE_DEVICES=0 python experiments/run_tyrone_gpu_suite.py --mode noise-qem --backend cupy --device 0 --resume
    ```
  - **Expected Output:** Complete, resume-safe multi-seed ablation & QEM JSON/LaTeX artifacts ready to pull back for the research paper & portfolio proof-of-work.

---

## Pending QPU Queue (IBM Quantum / Real QPU Backends)

- [ ] **Smoke-validate IBM Quantum Runtime credentials & target backend queue**
  - **Goal:** Verify `.env` (`IBM_QUANTUM_TOKEN`, `IBM_TARGET_BACKEND`) connects cleanly and inspect backend calibration/coupling map before submitting circuits.
  - **Note:** Confirm shot budget before submitting paid/limited-allocation jobs.

- [ ] **Live QPU end-to-end BF-DCQO + ZNE + IQO-BnB validation**
  - **Goal:** Execute small-to-medium coupled routing/microgrid instances on real QPU hardware, compare against MPS surrogate & classical baselines, and log raw counts + mitigated expectation values.

---

## Completed Runs
- **[x] 2026-12-03 — One-time environment bootstrap & GPU smoke test on `Tyrone`** (`main @ e0a8361`)
  - **Setup:** `uv 0.13.12`, Python `3.11.18`, `uv pip install -e ".[quantum,dev]"` (172 packages) + `cupy-cuda12x==14.2.0`.
  - **Tests:** `CUDA_VISIBLE_DEVICES=0 python -m pytest -q` → **33 passed, 2 warnings in 7.36s**. *(Note: use `python -m pytest` so repo root is on `sys.path` for `api`.)*
  - **GPU Smoke Check (`Tesla T4`, GPU 0):** `2048x2048` float32 matmul → **5.55 ms** on T4 GPU 0 vs **17.80 ms** on CPU.
