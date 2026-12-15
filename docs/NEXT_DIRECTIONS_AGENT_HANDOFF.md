# PravahaQ — Active Agent Handoff (`2026-12-15` — Feature Freeze / Stage-1 Outreach Gate)

**Last Repo Sync:** `2026-12-15 17:15 IST` (Pre-Share Credibility & Data-Truth Cleanup Pass **MERGED & VERIFIED ON `main`**: `85/85` pytest PASS, `ruff` clean, `anti_slop_check --strict` = `0` findings, `10/10` live-JSON paper figures verified, `frontend` `tsc && vite build` green, live browser QA `1440×900` & `390×844` = `0` errors / `0px` overflow / all mobile tap targets `>= 44px`).

> **CURRENT ACTIVE DIRECTIVE — NO ACTIVE WORKER TRACKS (VALIDATION GATE ACTIVE):**
> All blocking pre-share credibility, data-truth, security, and UX issues are resolved and merged into `main`.
> **Do NOT spin up new feature branches until Pushkar completes Stage-1 researcher outreach (8–10 DMs / Qiskit Community post using `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`) and records the outcome.**
>
> **Decision Rule (from `docs/PRODUCT_DIRECTION_AND_OUTREACH.md`):**
> - **If `>= 3 / 8` researchers confirm CLI/agent workflow pull (Path A):** Open Batch 6 for PyPI packaging (`pip install pravaha-q` / `uvx`), universal `--json` CLI output, and a thin local **PravahaQ MCP Server + `SKILL.md`** (never hosted BYOK web login).
> - **If `< 3 / 8` confirm workflow pull (Path B):** Keep `PravahaQ` cleanly frozen as a verified research & hardware portfolio flagship, publish the Stage-2 LinkedIn technical teardown (Draft C in `docs/PRODUCT_DIRECTION_AND_OUTREACH.md` upon Pushkar's approval), and redirect build time to the next highest-EV project.

---

## 0. Completed Pre-Share Cleanup Tracks (Merged `2026-12-15`)

| Branch | Status | Merged Commit | Verified Scope |
| :--- | :---: | :--- | :--- |
| **`exp/preshare-track1-truth-paper-cli-api`** | **MERGED & VERIFIED** | `4ff0e08` | Purged hardcoded synthetic Figs 5/7/8; fixed LaTeX underscore escaping in `run_full_frontier_benchmarks.py` & `paper_tables.tex`; removed unsourced abstract/body claims in `paper/main.tex`; synced `2026-12-10` artifacts across `paper/main.tex`, `README.md`, and `pravaha-q benchmarks`; fixed `doctor` `vinstalled` & notebook label; fixed `api/main.py` CORS (`allow_credentials=False` + explicit origins). |
| **`exp/preshare-track2-frontend-vercel-polish`** | **MERGED & VERIFIED** | `8a7c7c1` | Synced `2026-12-10` artifacts into `verifiedHardwareBenchmarks.ts`, Overview KPIs, & Hardware Proof; added interactive `IbmFezPostSelectionWidget` (`-37.0%` toggle); derived ZNE KPI live (`22.691 → 19.734`); replaced `Connect Local FastAPI` boolean flip with `/api/v1/health` probe + honest error alert; wired interactive `PipelineStageInspector` for Overview Steps `01`–`04`; added `Browser Heuristic Preview` framing; fixed `390×844` tap targets (`>= 44px`) & `STEP 03` Copy layout. |
