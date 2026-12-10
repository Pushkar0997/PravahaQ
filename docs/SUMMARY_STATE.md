# PravahaQ — Summary Engineering State

**Last Synced:** 2026-12-10 13:10 IST (**BATCH 4 MERGED & VERIFIED — Researcher-Ready Domain-Agnostic CLI/SDK (`Portfolio`/`MaxCut`/`JSON`), Evidence-Checked `README.md`, Cross-Vendor IBM + IQM Frontend & Paper Sync**; **CROSS-VENDOR LIVE REAL-QPU PROOF COMPLETE** on BOTH **156Q IBM Heron r2 `ibm_marrakesh`** (`dcbrknco36ts73d685m0`, `512` shots, depth `241`, `108` 2Q gates, raw valid optimal `"010101"` `4.7%`) AND **20Q IQM Resonance `garnet`** (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, depth `145`, `91` 2Q gates, **`#1` mode raw valid optimal `"010101"` at `9.4%`**), both achieving `F(x) = 7.167322`, `hamming = 0`; **`Tyrone` Tesla T4** verified **`N=27` (`134.22M` states in `63.23s`)**, **`chi=192` dense-MPS (`31.91s`)**, **`22.03×` dense-MPS (`chi=128`)**, **`21.33×` `BF-DCQO` (`N=22`)**, `#1 48V/6Q` adjoint PCE (`67.720`); **`72/72` pytest PASS**, `ruff` clean, `vite build` clean, `0` anti-slop findings, live browser QA `1440x900` & `390x844` = `0` console errors / `0` overflow!)  
**Repo:** `d:\Coding_Work\Quantum_Computing\PravahaQ` (`https://github.com/Pushkar0997/PravahaQ.git`)  
**Read `AGENTS.md`, `GPU_QPU_BACKLOG.md`, and `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md` first before starting any branch work.**

---

## 1. Current Verified Baseline (`main` — Ready for Batch 4)

| Subsystem | Current Verified State | Next Target (Batch 4) |
| :--- | :--- | :--- |
| **Core Math & Solvers** | `62/62` pytest PASS (`0` COBYLA warnings). Exact 3-body HUBO→Ising, slack-free unbalanced penalties, exact reverse-mode adjoint `L-BFGS-B` `MultistagePCE` (`#1` on `48V/6Q` at `67.720`), `BF-DCQO`, `IQO-BnB`, MILP min-Hamming repair. | Add generic QUBO/HUBO builders (`Portfolio`, `Max-Cut`, JSON) + working CLI/SDK (`Task 1`). |
| **GPU Engines (`Tyrone` Tesla T4)** | Dual-backend `numpy`/`cupy` with `AUTO_GPU_BOND_DIM_THRESHOLD = 64` and on-device `xp` diagonal. Verified `21.33×` `BF-DCQO` (`N=22`), `N=27` (`134.22M` states in `63.23s`), `22.03×` dense-MPS (`N=16, chi=128`), `chi=192` (`31.91s`). | Sync `N=27` & `chi=192` into Paper `Fig. 10`, `paper/main.tex`, `README.md`, and Frontend (`Tasks 1 & 2`). |
| **Cross-Vendor Live QPUs (IBM + IQM)** | **IBM Heron r2 `ibm_marrakesh`** (`dcbrknco36ts73d685m0`, `512` shots) & **IQM Resonance `garnet`** (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots) both executed live with single-register measure + big-endian decode, hitting exact `"010101"` (`F = 7.167322`, `hamming = 0`). CRN auto-redacted in `run_ibm_qpu_smoke.py`. | Surface side-by-side IBM vs. IQM comparison across `README.md`, Paper, and Frontend (`Tasks 1 & 2`). |
| **Noise & QEM (`noise_models.py`)** | Hardware-calibrated `O(N * 2^N)` noise × CVaR × ZNE (`24` runs on `Tyrone`): `73.1%` bias reduction at `p_2q = 0.001`, `52.2%` at `p_2q = 0.005`, honest saturation at `p_2q = 0.035`. | Highlight honest ZNE working range & saturation in `README.md` (`Task 1`). |
| **CI & Quality Gates** | All 3 `.github/workflows/*.yml` workflows GREEN on `main`; `anti_slop_check.py --strict` = `0 findings`; `frontend` `tsc && vite build` clean (`#0f766e` deep teal palette). | Re-verify after Batch 4 merges + live browser QA at `1440x900` & `390x844`. |

---

## 2. Active Hardware & Compute Pool

- **Tier A (Local Laptop):** Windows, `7.77 GB` RAM, 2-core i3, no GPU → code edits, audits, unit tests, `<2 min` smoke tests (`python -m pytest -q`).
- **Tier B (`Tyrone` / `ssh college-gpu`):** Ubuntu 20.04.6 LTS, 4× Tesla T4 (15 GiB VRAM, CUDA 13.0), 96 Xeon cores, 446 GiB RAM, `uv` Python `3.11.18` `.venv` with `cupy-cuda12x==14.2.0`. **Campus Ethernet only (intermittent holiday access).** Always check `nvidia-smi` and pin `CUDA_VISIBLE_DEVICES=<free_gpu_id>`.
- **Tier C (Real QPUs & Cloud):** IBM Quantum Open Plan (`qiskit-ibm-runtime==0.52.1`, ~`595s / 600s` remaining) + IQM Resonance Starter (isolated venv due to `qiskit==2.1.2` pin). Always run `--dry-run` first and confirm explicitly before spending QPU shots.

---

## 3. Active Batch 5 Goal (2 Disjoint Cloud Neon Tracks — First-Time User Onboarding & UX)
1. **Track 1 (`exp/batch5-cli-onboarding-ux` — Agent 1):** Zero-friction CLI onboarding (`pravaha-q demo`, `pravaha-q benchmarks`, `pravaha-q doctor`), grouped `--help` with examples, friendly no-arg output, and actionable validation errors.
2. **Track 2 (`exp/batch5-web-navigation-onboarding-ux` — Agent 2):** Refactor `frontend/` into a crisp 4-tab workspace (`Overview`, `Playground`, `Hardware Proof`, `Quickstart & CLI`), hide advanced physics sliders behind progressive disclosure, add an interactive CLI/Python snippet builder, and move optional `localhost:8000` FastAPI connect out of the topbar so live Vercel visitors never hit accidental red errors.
