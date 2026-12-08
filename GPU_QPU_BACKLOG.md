# PravahaQ — Real GPU (`Tyrone`) & QPU Validation Backlog

> **Purpose:** Queue heavy GPU benchmarks (for campus visits to `Tyrone` via `ssh college-gpu`) and real QPU experiments (IBM Quantum / other backends) so off-campus development never stalls and hardware time is spent efficiently in batches.

## How to Use
- **Off-campus:** Add items under **Pending GPU Queue** or **Pending QPU Queue** with the exact script/command, parameters, and what metric/artifact it should produce.
- **On-campus (`Tyrone`):** Run `nvidia-smi` first, pin a free GPU (`CUDA_VISIBLE_DEVICES=<id>`), execute items in order, and move completed items to **Completed Runs** with date + observed results.
- **Safety:** Never commit `.env` tokens, SSH credentials, or raw private IPs here.

---

## Pending GPU Queue (`Tyrone` — 4× Tesla T4, 96-core Xeon, 446 GiB RAM)

- [ ] **Batch 2A — `N=24` `BF-DCQO complex64` & Dense/2D High-Entanglement (`chi=64..128`) MPS GPU Scaling**
  - **Goal:** Complete `N=24` (`16.7M`-amplitude) `BF-DCQO` on T4 (`N=18..22` already verified up to **`10.41×`** T4 speedup!), and benchmark a 2D / dense-entanglement circuit where MPS bond dimension saturates `chi=64..128`.
  - **Target:** `Tyrone` (Tesla T4 GPU 0).

- [ ] **Batch 2B — Re-run 5-Seed `48V/84V` Ablation After Fixing `MultistagePCE` COBYLA `MAXFUN` Cap**
  - **Goal:** Fix the `COBYLA: Invalid MAXFUN` warning observed in Batch 1B (which under-converged `multistage_pce` at `48V/84V`) and re-run the `48V/84V` ablation on `Tyrone` 16 Xeon cores.

---

## Pending QPU Queue (IBM Quantum / Real QPU Backends)

- [ ] **Smoke-validate IBM Quantum Runtime credentials & target backend queue**
  - **Goal:** Verify `.env` (`IBM_QUANTUM_TOKEN`, `IBM_TARGET_BACKEND`) connects cleanly and inspect backend calibration/coupling map before submitting circuits.
  - **Note:** Confirm shot budget before submitting paid/limited-allocation jobs.

- [ ] **Live QPU end-to-end BF-DCQO + ZNE + IQO-BnB validation**
  - **Goal:** Execute small-to-medium coupled routing/microgrid instances on real QPU hardware, compare against MPS surrogate & classical baselines, and log raw counts + mitigated expectation values.

---

## Completed Runs
- **[x] 2026-12-08 — High-`N` (`N=18, 20, 22`) Steady-State `BF-DCQO` Tesla T4 vs Xeon Scaling** (`main @ f9a1837`, saved in `experiments/results/tyrone_runs/high_n_bfdcqo_scaling.json`)
  - **`N=18` (`262k` amps):** CPU `1,060.84 ms` → T4 `c128` `861.43 ms` (`1.23×`) → T4 `c64` **`191.78 ms` (`5.53×`)**, identical `best = -17.4008` (`34 MiB` pool).
  - **`N=20` (`1.05M` amps):** CPU `4,881.22 ms` → T4 `c128` `3,104.84 ms` (`1.57×`) → T4 `c64` **`594.88 ms` (`8.21×`)**, identical `best = -14.9807` (`170 MiB` pool).
  - **`N=22` (`4.19M` amps):** CPU `34,566.06 ms` (`34.57s`) → T4 `c128` `13,700.17 ms` (`2.52×`) → T4 `c64` **`3,319.24 ms` (`10.41×` speedup!)**, identical `best = -18.8434` (`714 MiB` pool). *(SSH connection reset before `N=24` finished.)*
- **[x] 2026-12-08 — Live Batch 1A + Batch 1B Full Benchmark Suite on `Tyrone` (`Tesla T4` GPU 0 + 16 Xeon cores)** (`main @ f9a1837`)
  - **Tests:** `45 passed, 2 warnings in 4.83s` on `Tyrone` (`Python 3.11.18`, `cupy-cuda12x==14.2.0`).
  - **Exact CPU vs T4 CuPy Parity:** `MPS N=12 chi=32` (`<H> = -4.806300`, `582` unique bitstrings identical); `BF-DCQO N=16` with 3-local cubic terms (`<H> = -10.837255`, `best = -17.100000` identical).
  - **Batch 1A GPU Scaling (`87` runs synced to `experiments/results/tyrone_runs/`):**
    - `BF-DCQO` crosses over at `N=16` (`209.45 ms` T4 FP64 / `127.80 ms` T4 FP32 vs `266.85 ms` CPU) and hits **`3.98×` speedup at `N=18`** (`225.35 ms` T4 `complex64`, `19.5 MiB` VRAM vs `896.76 ms` CPU `complex128`).
    - Low-entanglement 1D-chain `MPS` (`N=8..24`, exact by `chi=16`) stays faster on Xeon CPU (`181.97 ms` at `N=24` vs `881.81 ms` T4 `complex64`) due to small-matrix cuSOLVER SVD launch overhead.
  - **Batch 1B Ablation (`100` runs in `12.69s`) & Noise-QEM (`24` runs in `0.40s`):**
    - `100.0%` repaired feasibility across all 4 scales (`8Q`, `12Q`, `48V/6Q`, `84V/7Q`) × 5 seeds. At `8Q`/`12Q`, `bf_dcqo_iter4` & `mps_tensor_network` (`7.709`/`7.904`, `0.00` Hamming) beat `random_repair` (`8.925`/`10.729`) and `simulated_annealing` (`8.882`/`10.872`). Observed `COBYLA MAXFUN` warning explaining `multistage_pce` under-convergence at `48V/84V`.
    - Hardware ZNE (`c=0`) cuts depolarizing bias by **`73.1%`** at `p_2q=0.001` (`19.540 -> 17.701` vs ideal `17.023`), **`52.2%`** at `p_2q=0.005`, and **`27.0%`** at `p_2q=0.010`, saturating honestly at `p_2q=0.035`.
- **[x] 2026-12-03 — One-time environment bootstrap & GPU smoke test on `Tyrone`** (`main @ e0a8361`)
  - **Setup:** `uv 0.13.12`, Python `3.11.18`, `uv pip install -e ".[quantum,dev]"` (172 packages) + `cupy-cuda12x==14.2.0`.
  - **Tests:** `CUDA_VISIBLE_DEVICES=0 python -m pytest -q` → **33 passed, 2 warnings in 7.36s**. *(Note: use `python -m pytest` so repo root is on `sys.path` for `api`.)*
  - **GPU Smoke Check (`Tesla T4`, GPU 0):** `2048x2048` float32 matmul → **5.55 ms** on T4 GPU 0 vs **17.80 ms** on CPU.
