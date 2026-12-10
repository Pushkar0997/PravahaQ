# PravahaQ — Real GPU (`Tyrone`) & QPU Validation Backlog

> **Purpose:** Queue heavy GPU benchmarks (for campus visits to `Tyrone` via `ssh college-gpu`) and real QPU experiments (IBM Quantum / other backends) so off-campus development never stalls and hardware time is spent efficiently in batches.

## How to Use
- **Off-campus:** Add items under **Pending GPU Queue** or **Pending QPU Queue** with the exact script/command, parameters, and what metric/artifact it should produce.
- **On-campus (`Tyrone`):** Run `nvidia-smi` first, pin a free GPU (`CUDA_VISIBLE_DEVICES=<id>`), execute items in order, and move completed items to **Completed Runs** with date + observed results.
- **Safety:** Never commit `.env` tokens, SSH credentials, or raw private IPs here.

---

## Pending GPU Queue (`Tyrone` — 4× Tesla T4, 96-core Xeon, 446 GiB RAM)

- [ ] **Optional Next Stretch — `chi=256` Dense-MPS (`N=16`) or Multi-Seed 3-Body Portfolio Variance Sweep**
  - **Goal:** `N=20, chi=128` (`68.60s`) and `24`-asset 3-body Portfolio HUBO (`38.80s`) already succeeded; optional follow-up if needed for journal revision.
  - **Target:** `Tyrone` (Tesla T4 GPU 0).

---

## Pending QPU Queue (IBM Quantum / IQM Resonance / Real QPU Backends)

- [ ] **IBM Open Plan Budget Guard (`10 min/mo`):** Only ~5–8s total used across `ibm_marrakesh` (`6Q`, 512 shots) and `ibm_fez` (`10Q`, 1024 shots). Keep remaining budget (~590s) for a future 10Q–12Q ZNE (`c=1,3`) or sparse 3-Body Portfolio QPU run after `--dry-run`.

---

## Completed Runs
- **[x] 2026-12-10 — LIVE 10-QUBIT COUPLED EDGE-AI + 2-MODE MICROGRID HUBO on IBM Heron r2 (`ibm_fez`, 156 qubits)** (`main @ 529d46d`, artifact: `experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json`)
  - **Job ID:** `dcd696co4aoc73fh4c60` (`execution_mode = HARDWARE`, `is_fallback = false`, auto-selected via `least_busy`, `pending_jobs = 1`, `median_2q_error = 0.00268`).
  - **Circuit & Shots:** `IBM-Smoke-2N-3T-2R` (`10` qubits, `1,024` states — **16× larger Hilbert space** than 6Q, coupling BOTH task routing and 2-mode microgrid power selection!), `1,024` shots, transpiled (`opt_level=3`) to `188` native 2Q gates, depth `328`.
  - **Observed Hardware Output & Key Empirical Finding:**
    - Out of `1,024` states, only **`26` (`2.54%`)** are feasible. **`ibm_fez` sampled `108 / 1,024` (`10.55%`) raw feasible shots — a `4.15×` feasibility enrichment over uniform random guessing**, hitting **`25 / 26`** feasible states!
    - **`ibm_fez` directly sampled the EXACT global optimum `"0101011001"` (`F(x) = 6.367322`, `4` shots) and the #2 optimum `"0101101010"` (`F(x) = 7.581103`, `9` shots)!**
    - Because an infeasible state (`"0101011010"`, `E_ising = 3.091`) sat lower in unbalanced Ising penalty energy than the true feasible optimum (`"0101011001"`, `E_ising = 6.041`), raw `argmin(E_ising)` + MILP repair produced feasible `"0110011010"` (`F = 10.106794`, Hamming `2`), whereas **validator-filtered post-selection** over the exact same real `ibm_fez` shots recovered the **exact global optimum `F = 6.367322` (`-37.0%` cost)**.
- **[x] 2026-12-10 — Live Domain-Agnostic 3-Body Markowitz Portfolio HUBO (`16, 20, 24` Assets) + `N=20, chi=128` Dense-MPS + 3-Seed `N=18..24` Variance Sweep on `Tyrone` Tesla T4 GPU 0** (`main @ 529d46d`, artifacts: `experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json`, `experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json`)
  - **3-Body Markowitz Portfolio HUBO (`BF-DCQO`, slack-free budget cap + cubic sector triads):**
    - `16` Assets (`K=8`, `5` triads, `65.5K` states): `778.35 ms` T4 `c64` vs `2,728.98 ms` Xeon (`3.51×`), valid budget (`7 <= 8`, `E[R] = 1.3854`).
    - `20` Assets (`K=10`, `6` triads, `1.05M` states): **`2,742.45 ms` (`2.74s`) T4 `c64`** vs `38,359.77 ms` (`38.36s`) Xeon (**`13.99×` speedup**, `68.0 MiB` pool), valid budget (`10 <= 10`, `E[R] = 1.9170`).
    - `24` Assets (`K=12`, `8` triads, **`16.78M` states**): **`38.80s` T4 `c64`** (`1.06 GiB` pool), valid budget (`11 <= 12`, `E[R] = 2.3050`, `Var = 1.17972`).
  - **`Dense-MPS N=20, chi=128`:** Completed in **`68.60s`** (`achieved_max_bond = 128`, `5.08 GiB` pool, `best = -22.8451`).
  - **3-Seed (`42, 108, 256`) `BF-DCQO` T4 Variance Sweep (`multiseed_t4_variance.json`):** `N=18`: `158.23 ± 4.40 ms`; `N=20`: `387.74 ± 24.22 ms`; **`N=22`: `1,460.17 ± 9.93 ms` (`0.68%` CV, `23.67×` mean speedup vs Xeon `34.57s`)**; `N=24`: `6,503.40 ± 70.46 ms` (`1.08%` CV).
- **[x] 2026-12-08 — SECOND REAL-QPU VENDOR LIVE EXECUTION on IQM Resonance (`garnet`, 20-qubit square-lattice QPU)** (`main @ 5daf76e`, artifact: `experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json`)
  - **Job ID:** `01a254c8-8f80-724c-b84c-0c87d9f11e2e` (`execution_mode = HARDWARE`, `is_fallback = false`, `256` shots — ultra-frugal!).
  - **Topology Advantage (`square-lattice` vs `heavy-hex`):** Transpiled to only **`91` 2Q gates / depth `145`** (vs `108` 2Q / depth `241` on `ibm_marrakesh`).
  - **Observed Hardware Output:** Exact global optimum **`"010101"`** was the **#1 most-sampled bitstring (`24/256 = 9.4%`)**, **`raw_validation.is_valid = true`**, **`operational_cost_f = 7.167322`**, **`hamming_distance = 0`**!
- **[x] 2026-12-08 — `N=27` (`134.22M` Amplitudes!) `BF-DCQO` & `chi=192` Dense-MPS on `Tyrone` Tesla T4 GPU 0** (`main @ 5daf76e`, artifact: `experiments/results/tyrone_runs_batch2/batch3_gpu_stretch.json`)
  - **`Dense-MPS N=16, chi=192`:** **`31.91s`** (`achieved_chi = 192`, `trunc_err` cut `1.04 → 0.4103`, `10.09 GiB` VRAM pool).
  - **`BF-DCQO N=27` (`134,217,728` quantum states!):** **`63.23s`** on a single Tesla T4 (`8.50 GiB` VRAM pool, `<H> = -13.8170`, `best = -23.4311`).
- **[x] 2026-12-08 — FIRST LIVE REAL-QPU EXECUTION on IBM Heron r2 (`ibm_marrakesh`, 156 qubits)** (`main @ 7908308`, artifact: `experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json`)
  - **Job ID:** `dcbrknco36ts73d685m0` (`execution_mode = HARDWARE`, `is_fallback = false`, auto-selected via `least_busy`).
  - **Circuit & Shots:** `IBM-Smoke-2N-3T-1R` (`6` qubits), `512` shots, transpiled (`opt_level=3`) to `108` native 2Q gates, depth `241`, `22.47s` end-to-end wall-clock.
  - **Observed Hardware Output:** Raw QPU `best_bitstring = "010101"` (`24` counts), **`raw_validation.is_valid = true`**, **`operational_cost_f = 7.167322`**, **`hamming_distance = 0`** (matching exact classical optimum `7.167` straight from superconducting hardware!).
- **[x] 2026-12-08 — `N=26` (`67,108,864` Amplitudes!) `BF-DCQO complex64` Stretch Run on `Tyrone` Tesla T4 GPU 0** (`main @ 24ac4ee`, saved in `experiments/results/tyrone_runs_batch2/bfdcqo_n26_gpu.json`)
  - **Result:** Completed 3 BF-DCQO iterations + 1,024 shots on a **67.11M-state Hilbert space** in **`29,757.58 ms` (`29.76s`)** using only **`4,352.0 MiB` (`4.25 GiB`)** CuPy VRAM pool (`<H> = -12.5037`, `best = -19.2259`).
- **[x] 2026-12-08 — Live Batch 2A + Batch 2B on `Tyrone` (`Tesla T4` GPU 0 + 16 Xeon cores)** (`main @ 314a9d4`, saved in `experiments/results/tyrone_runs_batch2/`)
  - **Tests:** `55 passed, 1 warning in 12.16s` on `Tyrone` (`0` COBYLA warnings).
  - **On-Device `xp` Diagonal `BF-DCQO` (`bfdcqo_n24_gpu.json`):**
    - `N=22` (`4.19M` amps): dropped `3,319 ms (714 MiB)` → **`1,620.38 ms` (`272 MiB` VRAM) = `21.33×` faster than Xeon CPU (`34.57s`)**, identical `best = -18.8434`.
    - `N=24` (`16.78M` amps): completed in **`6,463.92 ms` (`6.46s`, `1,360 MiB` VRAM, `best = -23.5932`)**!
  - **Dense 2D/All-to-All `MPS` GPU Crossover (`32` runs: `52.50s` T4 `c64` vs `464.79s` Xeon CPU `c128` = `8.85×` suite speedup):**
    - Validates `chi >= 64` crossover empirically: CPU faster at `chi = 16, 32`; T4 crushes CPU at `chi = 64, 128` (`N=14, chi=128`: **`14.33×`** `4.01s` vs `57.43s`; `N=16, chi=128`: **`22.03×`** **`15.15s` vs `333.79s`**, identical `trunc_err = 1.04e+00`, `5.47 GiB` VRAM).
  - **Batch 2B 5-Seed Multi-Scale Ablation (`100` runs in `5.09s`, `0` warnings):**
    - `Large-Compressed-48V-6Q`: `multistage_pce` improved **`76.620 → 67.720`** (**#1 best solver**, beating `greedy_repair` `68.030`, `simulated_annealing` `69.969`, `random_repair` `77.312`).
    - `Industrial-Compressed-84V-7Q`: `multistage_pce` improved **`116.876 → 103.952`** (`-11.1%`, beating `random_repair` `110.022`, `0` warnings).
    - Smart `auto` `chi>=64` routing cut `mps_tensor_network` ablation p95 latency **`28.4×`** at `12Q` (`10,835 ms → 380.9 ms`) and **`199×`** at `8Q` (`7,148 ms → 35.8 ms`).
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
