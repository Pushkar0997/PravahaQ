# PravahaQ — Summary Engineering State

**Last Synced:** 2026-12-22 14:20 IST (**FULL-CHIP 156Q & 100Q REAL S&P-500 LIVE `ibm_kingston` + 100Q TESLA T4 MPS UTILITY BENCHMARK COMPLETE**; `110/110` pytest PASS; `README.md` upgraded to `README_GOLD_STANDARD.md` with Figs. 8, 10, 11, 12; `D:\Coding_Work\_LAUNCH_ASSETS\PravahaQ\` launch kit updated for LinkedIn, Qiskit Advocate Discord, Qiskit Slack, X, and Reddit; portable `ViniyoQ`/`PramitiQ` 100Q/156Q real S&P-500 dataset & hardware JSONs exported!)  
**Repo:** `d:\Coding_Work\Quantum_Computing\PravahaQ` (`https://github.com/Pushkar0997/PravahaQ.git`)  
**Read `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`, and `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md` first before starting any branch work.**

---

## 1. Current Verified Baseline (`main` — Cleared for Stage-1 Researcher Outreach)

| Subsystem | Current Verified State (`main`) | Status / Gate |
| :--- | :--- | :--- |
| **Core Math, Solvers & Domain Builders** | `110/110` pytest PASS (`0` COBYLA warnings). Exact 3-body HUBO→Ising, slack-free unbalanced penalties, reverse-mode adjoint `L-BFGS-B` `MultistagePCE` (`#1` on `48V/6Q` at `67.720`), `BF-DCQO` / `CVaR-BF-DCQO`, `IQO-BnB`, MILP repair, domain-agnostic `Portfolio`/`Max-Cut`/JSON builders (`generic_hubo.py`), and 100Q/156Q heavy-hex S&P-500 portfolio utility engine (`utility_portfolio_100q.py`, `utility_100q_bfdcqo.py`). | **Verified & Ready** for public launch & `ViniyoQ`/`PramitiQ` reuse. |
| **CLI, SDK & FastAPI Control Plane** | Zero-confusion CLI (`demo`, `benchmarks`, `doctor`, `optimize`, `compile`) synced with hardware artifacts, clean `doctor` formatting, and explicit CORS allowlist (`allow_credentials=False`) in `api/main.py`. | **Verified & Ready** for external researchers. |
| **GPU Engines (`Tyrone` Tesla T4)** | Dual-backend `numpy`/`cupy` with `AUTO_GPU_BOND_DIM_THRESHOLD = 64` and on-device `xp` diagonal. Verified **100Q Sparse Heavy-Hex MPS (`χ=16/32/64` in `18.0s / 33.4s / 71.3s`, `29.5 MiB` VRAM, RCM bandwidth `79→9`, repaired best `2.430`)**, 3-seed `N=22` `BF-DCQO` **`1.46 ± 0.01s`** (`0.68%` CV, **`23.67×`** vs Xeon `34.57s`), `N=24` `6.50 ± 0.07s`, `N=27` (`134.22M` amps in `63.23s`), **24-asset 3-body Markowitz Portfolio (`38.80s`, `13.99×` at 20A)**, **`N=20, chi=128` dense-MPS (`68.60s`)**, `N=16, chi=128` (`22.03×`), `chi=192` (`31.91s`). | **Synced across** `README`, Web UI, and `Tyrone` artifacts. |
| **Cross-Vendor Live QPUs (4 Chips: IBM + IQM)** | Live hardware runs (`ExecutionMode.HARDWARE`, `is_fallback=false`, CRN redacted) across 4 QPUs: **IBM `ibm_kingston` Full-Chip 156Q & 100Q Real S&P-500 (`0.188%` 2Q err, `XY4` DD + Twirling, `0` SWAPs)** — 100Q `CVaR-BF-DCQO` (`dcl3g7m3bgfs73dr75ig`..`dcl3gocs3rfc73bd395g`, depth `43–44`, `8.74%` raw exact-$K$ = **`101.2×` random**, `-0.0037` Sharpe `2.04`) crushed matched-depth live `100Q QAOA p=1` (`dcl3fscs3rfc73bd3880`, `0.024%`, `+0.400`) & Random (`+0.558`), while **Full-Chip 156Q** (`dcl3gspkg2os73en6ejg`..`dcl3hd63bgfs73dr778g`, depth `43–49`, `500` `cz`) achieved **`16,026×` exact-$K$ enrichment** (`3.76%`), **`-80.9%`** monotonic `CVaR-10%` drop, and **`-68.1%`** fewer repair flips (honest classical `HiGHS`/`SA` baseline: `-0.415` at 100Q, `3.345` at 156Q); plus earlier 2-iter unweighted 100Q `ibm_kingston` (`dcl38f4f4m3s73ch18h0`, `dcl38hcs3rfc73bd30gg`), **IBM `ibm_fez` 10Q** (`dcd696co4aoc73fh4c60`, `4.15×` enrichment, `-37.0%` validator post-selection win), **IBM `ibm_marrakesh` 6Q** (`dcbrknco36ts73d685m0`), and **IQM `garnet` 6Q** (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `-39.8%` depth, `#1` mode `9.4%`). | **Synced across** `README`, `Utility100qCard` UI, Fig. 11/12, and Launch Kit. |
| **Paper, Figures & LaTeX Tables** | All hardcoded synthetic arrays purged from `paper/build_paper_and_figures.py` (all 10 figures 100% live-JSON/solver-driven); unsourced abstract/body claims removed from `paper/main.tex`; `experiments/run_full_frontier_benchmarks.py` properly escapes LaTeX underscores in `experiments/results/paper_tables.tex`. | **Verified** (`10/10` PDFs built cleanly; `0` unescaped underscores). |
| **Web Showcase (`pravaha-q.vercel.app`)** | 4-tab workspace (`Overview`, `Playground`, `Hardware Proof`, `Quickstart & CLI`), interactive `ibm_fez` 10Q post-selection toggle, interactive Overview Steps `01`–`04` Stage Inspector, live-sourced ZNE KPI (`22.691 → 19.734`), honest `Browser Heuristic Preview` framing, real `/api/v1/health` probe for Local FastAPI, and mobile (`390×844`) tap targets `>= 44px` (`0px` overflow). | **Verified** (`tsc && vite build` green, `anti_slop_check --strict` = `0`, live browser QA PASS). |

---

## 2. Active Hardware & Compute Pool

- **Tier A (Local Laptop):** Windows, `7.77 GB` RAM, 2-core i3, no GPU → code edits, audits, unit tests, `<2 min` smoke tests (`python -m pytest -q`).
- **Tier B (`Tyrone` / `ssh college-gpu`):** Ubuntu 20.04.6 LTS, 4× Tesla T4 (15 GiB VRAM, CUDA 13.0), 96 Xeon cores, 446 GiB RAM, `uv` Python `3.11.18` `.venv` with `cupy-cuda12x==14.2.0`. **Campus Ethernet only (intermittent holiday access).** Always check `nvidia-smi` and pin `CUDA_VISIBLE_DEVICES=<free_gpu_id>`.
- **Tier C (Real QPUs & Cloud):** IBM Quantum Open Plan (`qiskit-ibm-runtime==0.52.1`, ~`590s / 600s` remaining) + IQM Resonance Starter (isolated venv due to `qiskit==2.1.2` pin). Always run `--dry-run` first and confirm explicitly before spending QPU shots.

---

## 3. Active Direction & Validation Gate (Locked 2026-12-11 — Read `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`)
- **Pause New Feature Builds Until External Signal:** Stage is *built, credibility-audited & hardware-verified, `0` external users*. Run Stage-1 targeted outreach to 8–10 quantum researchers / Qiskit Advocates using the ready-to-send drafts in `docs/PRODUCT_DIRECTION_AND_OUTREACH.md` and log every reply there.
- **Rejected Explicitly:** No hosted web login or BYOK QPU key submission on `vercel.app` (zero credential trust, `$0` hosting lock, crowded by qBraid/Strangeworks/Classiq/IBM). Keep website as zero-login showcase + Browser Heuristic Preview.
- **Gated Next Build (`>= 3/8` workflow-pull replies):** PyPI release (`pip install pravaha-q` / `uvx`), universal `--json` CLI output, and thin local **PravahaQ MCP Server + `SKILL.md`** for coding agents (Claude Code, Antigravity, Cursor, Codex) using users' own local `.env` QPU keys and GPUs. If `< 3/8`, publish the Stage-2 LinkedIn technical teardown (after Pushkar's approval) and move engineering time to the next highest-EV project.
