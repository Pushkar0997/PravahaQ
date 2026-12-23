# PravahaQ — Repository Agent Memory, Engineering Laws & Compute Routing

> **Cross-Project Shared Memory (READ FIRST):** Before planning heavy compute, UI upgrades, or cross-repo quantum reuse (`ViniyoQ` / `PramitiQ`), read `D:\Coding_Work\_AGENT_MEMORY\INDEX.md` (`COMPUTE_AND_PROJECT_SYNERGY.md`, `ENGINEERING_LESSONS.md`, and `FULLSTACK_AND_UI_PLAYBOOK.md`).

---

## 1. Product Form Factor & Locked Strategic Scope
- **Core Product:** Open-source domain-agnostic Python CLI (`pravaha-q`), SDK (`PravahaClient`), and cross-vendor QPU/GPU benchmarking engine (3-body HUBO, `BF-DCQO`, `Multistage PCE`, `IQO-BnB`, CuPy `MPS`, deterministic `scipy.optimize.milp` feasibility repair).
- **Web Companion (`https://pravaha-q.vercel.app`):** Permanently a **zero-login Interactive Technical Showcase & Browser Heuristic Preview**. Do **NOT** add hosted user logins, multi-tenant SaaS billing, or BYOK QPU key submission forms.
- **Locked Validation Gate:** Follow `D:\Coding_Work\_AGENT_MEMORY\PravahaQ_archive\PRODUCT_DIRECTION_AND_OUTREACH.md` (`>= 3 / 8` researcher workflow-pull replies required before investing in PyPI + local MCP server packaging).

---

## 2. Compute Tiers & Access Constraints

### Tier A — Local Laptop (Always Available)
- **Specs:** Windows, `7.77 GB` RAM, 2-core / 4-thread Intel i3, no discrete GPU.
- **Allowed:** Code edits, math/logic verification, unit tests (`python -m pytest -q`), `<2 min` smoke tests (`python` 3.13+, `n_jobs=2`, `OMP_NUM_THREADS=2`), Vite builds (`npm run build`), and browser QA.
- **Forbidden:** Heavy MPS/tensor-network sweeps, large benchmark matrices, local Docker builds, or unbounded parallel test runs.

### Tier B — College GPU Server (`Tyrone`, SSH alias `college-gpu`)
- **Specs:** Ubuntu 20.04.6 LTS (`GLIBC 2.31`), 4× NVIDIA Tesla T4 (`15 GiB` VRAM each, Driver `580.126.09`, CUDA `13.0`), 96 cores (`Intel Xeon Gold 5220R @ 2.20 GHz`), `~446 GiB` available RAM, `2.5 TB` free on `/home`.
- **Python & SSH Hygiene:** System `/usr/bin/python3` is older than `pyproject.toml`'s `requires-python = ">=3.10"` — use `uv` in user-space (Python `3.11.18` `.venv`). From Windows PowerShell, pipe multi-line bash via stdin (`Get-Content -Raw script.sh | ssh -o BatchMode=yes college-gpu "tr -d '\r' | bash -s"`), never nested inline double quotes.
- **Shared Node Discipline:** Check `nvidia-smi` first, pin ONLY idle GPUs (`CUDA_VISIBLE_DEVICES=<free_gpu_id>`), and cap CPU threads politely (`OMP_NUM_THREADS=12`).
- **Access Limitation (CRITICAL):** Reachable **only on college Ethernet** (intermittent during breaks). Never block off-campus work waiting for `Tyrone`; queue jobs in `D:\Coding_Work\_AGENT_MEMORY\COMPUTE_AND_PROJECT_SYNERGY.md` (historical logs archived in `D:\Coding_Work\_AGENT_MEMORY\PravahaQ_archive\`).
- **Credentials:** Stored locally in `C:\Users\Dell\.ssh\config` (never commit IPs, usernames, or passwords).

### Tier C — Cloud & Real QPU Pool (Remote / Off-Campus)
- **Real QPUs:** IBM Quantum Open Plan (`10 min/mo` = `600s/mo`, ~`590s` remaining; `qiskit-ibm-runtime==0.52.1`, `IBM_TARGET_BACKEND=least_busy`) and IQM Resonance Starter (keep `iqm-client[qiskit]` in an isolated venv due to its `qiskit==2.1.2` pin). Always run `0`-shot `--dry-run` first, auto-redact CRNs/tokens, and confirm explicitly with Pushkar before spending QPU shots.
- **Cloud Compute:** 2 external Cloud Neon workers (branch-isolated via `Pushkar0997/PravahaQ`), Kaggle MCP (`30h` GPU / `20h` TPU weekly), GitHub Codespaces, Google Colab, GitHub Actions CI.

---

## 3. Binding Engineering Laws (From `ENGINEERING_LESSONS.md`)
1. **Law 1 — Day-0 Lower-Bound & Classical Baseline Gate:** Before burning GPU or QPU budget on new ansätze, higher bond dimensions ($\chi$), or larger scales, run a `< 30s` HiGHS MILP / Simulated Annealing baseline and compute theoretical VRAM/FLOP ceilings. Report honest crossovers and negative results verbatim.
2. **Law 3 — Contract-Exact Dry-Runs (Zero Permissive Mocks):** Every `--dry-run` hardware harness must enforce exact IBM Heron / IQM Garnet ISA gates, single-register measurement, big-endian bitstring decoding, and CRN/token redaction before touching live QPU queues.
3. **Law 5 — Alternating Discrete-Continuous Fixed Point:** For coupled discrete-continuous optimization (`MultistagePCE`, `BF-DCQO` + MILP repair, portfolio cardinality/sector constraints), alternate discrete repair/coordinate polish with continuous parameter optimization until convergence rather than trusting one-shot post-hoc rounding.

---

## 4. UI Craft, Design Gate & Pre-Ship Verification (From `ui-craft` & `FULLSTACK_AND_UI_PLAYBOOK.md`)
- **Read `DESIGN.md` before any frontend edit.** Maintain the locked Architectural Light Grid + Interactive Technical Paper aesthetic (`#FAFAFA` / `#FFFFFF` ground, `#0F172A` ink, `#0F766E` deep teal accent; zero purple/violet/indigo hexes, zero hype copy, cohesive `1.5px` stroke `lucide-react` icons, `tabular-nums`, hard clutter budgets, Zero-Domain-Knowledge 3-Second plain-English hero).
- **Mandatory Static & Build Gates:**
  - `python -m pytest -q` (`0` failures, `0` COBYLA warnings)
  - `python C:\Users\Dell\.gemini\config\hooks\anti_slop_check.py <changed_files> --strict --strict-warn` (`0` errors, `0` warnings — zero `transition: all`, required `prefers-reduced-motion`, zero purple slop, zero silent `except`)
  - `cd frontend && npx tsc --noEmit && npm run build` (single-commit push only after green build to avoid Vercel WIP failure emails)
- **Mandatory Live Browser Geometry Audit (for UI changes):** Inspect live at `1440×900` AND `390×844` (`0` console/page errors, `0` 404/broken images, `0px` horizontal overflow, `0px` HUD overlap, mobile tap targets `>= 44px`, `<input>`/`<select>` `>= 16px` mobile font size, 5-axis rubric `>= 9.0/10` showcase target).

---

## 5. Parallel Multi-Agent Branch Isolation & Authorship Lock
- **`main` is LOCKED** to the Lead Coordinator / Verifier (audit pushes, run live GPU/QPU/browser verifications, merge wins, update `AGENTS.md`, `DESIGN.md`, and local `_AGENT_MEMORY/PravahaQ_archive/` logs — keep public `docs/` strictly free of internal agent sprint logs).
- Parallel workers MUST work strictly inside their assigned feature branch (`exp/<track>`) and exclusively inside `Exclusively Owned Files`.
- **Authorship Lock:** All commits and PRs MUST be authored solely as **Pushkar Kumar** — **NEVER** add `Co-Authored-By:` or any AI/agent attribution anywhere.
