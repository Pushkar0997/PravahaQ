# PravahaQ — Summary Engineering State

**Last Synced:** 2026-12-15 17:15 IST (**PRE-SHARE CREDIBILITY & DATA-TRUTH CLEANUP COMPLETE — CLEARED FOR STAGE-1 RESEARCHER OUTREACH**; `85/85` pytest PASS (`0` COBYLA warnings), `ruff` clean, `anti_slop_check.py --strict` = `0` findings, all 10 live-JSON paper figures verified with zero synthetic arrays or unescaped LaTeX underscores, `frontend` `tsc && vite build` green + live `1440×900` & `390×844` browser QA `0` errors / `0px` overflow / all mobile tap targets `>= 44px`, and all 4 public surfaces (`README.md`, `paper/main.tex`, `pravaha-q benchmarks`, `https://pravaha-q.vercel.app`) 100% synced to committed `2026-12-10` hardware artifacts!)  
**Repo:** `d:\Coding_Work\Quantum_Computing\PravahaQ` (`https://github.com/Pushkar0997/PravahaQ.git`)  
**Read `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`, and `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md` first before starting any branch work.**

---

## 1. Current Verified Baseline (`main` — Cleared for Stage-1 Researcher Outreach)

| Subsystem | Current Verified State (`main`) | Status / Gate |
| :--- | :--- | :--- |
| **Core Math, Solvers & Domain Builders** | `85/85` pytest PASS (`0` COBYLA warnings). Exact 3-body HUBO→Ising, slack-free unbalanced penalties, reverse-mode adjoint `L-BFGS-B` `MultistagePCE` (`#1` on `48V/6Q` at `67.720`), `BF-DCQO`, `IQO-BnB`, MILP min-Hamming repair, plus domain-agnostic `Portfolio`, `Max-Cut`, and JSON HUBO builders (`generic_hubo.py`). | **Frozen** pending `>= 3/8` researcher outreach signal. |
| **CLI, SDK & FastAPI Control Plane** | Zero-confusion CLI (`demo`, `benchmarks`, `doctor`, `optimize`, `compile`) synced with all `2026-12-10` artifacts (`10Q ibm_fez`, `24A` Portfolio GPU, `N=20 chi=128` MPS, 3-seed `N=22` `23.67×`), clean `doctor` formatting, and explicit CORS allowlist (`allow_credentials=False`) in `api/main.py`. | **Verified & Ready** for external researchers. |
| **GPU Engines (`Tyrone` Tesla T4)** | Dual-backend `numpy`/`cupy` with `AUTO_GPU_BOND_DIM_THRESHOLD = 64` and on-device `xp` diagonal. Verified 3-seed `N=22` `BF-DCQO` **`1.46 ± 0.01s`** (`0.68%` CV, **`23.67×`** vs Xeon `34.57s`), `N=24` `6.50 ± 0.07s`, `N=27` (`134.22M` amps in `63.23s`), **24-asset 3-body Markowitz Portfolio (`38.80s`, `13.99×` at 20A)**, **`N=20, chi=128` dense-MPS (`68.60s`)**, `N=16, chi=128` (`22.03×`), `chi=192` (`31.91s`). | **Synced across** `README`, Paper, CLI, and Web UI. |
| **Cross-Vendor Live QPUs (IBM + IQM)** | 3 live runs (`ExecutionMode.HARDWARE`, `is_fallback=false`, CRN redacted): **IBM `ibm_marrakesh` 6Q** (`dcbrknco36ts73d685m0`, `512` shots, `4.7%` optimal `"010101"`), **IQM `garnet` 6Q** (`01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, `-39.8%` depth, `#1` mode `9.4%`), and **IBM `ibm_fez` 10Q** (`dcd696co4aoc73fh4c60`, `1,024` shots, **`4.15×` feasibility enrichment**, exact `"0101011001"` `F=6.367322`, **`-37.0%`** cost cut from validator post-selection vs blind `argmin(E_ising)` + MILP repair). | **Synced across** `README`, Paper, CLI, and interactive Web toggle. |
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
