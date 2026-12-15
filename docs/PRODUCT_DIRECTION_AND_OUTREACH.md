# PravahaQ — Product Direction, Agent-Era Strategy & Researcher Outreach

**Last Updated:** 2026-12-15  
**Current Stage:** Built, credibility-audited & hardware-verified (`10` Stage-1 researcher DMs sent `2026-12-15`; awaiting replies)  
**Primary Bottleneck:** External validation & distribution — **NOT** more infrastructure or UI features.

---

## 1. Strategic Product Direction (Locked)

### A. What We Will NOT Build (Rejected Explicitly)
- **No Hosted Website Login or BYOK QPU Job Submission (`vercel.app`):**
  1. **Zero credential trust:** Serious quantum researchers and engineers will not paste personal/lab IBM Cloud or IQM Resonance API keys into a third-party student web form tied to scarce QPU quotas.
  2. **Compute & timeout mismatch (`$0` lock):** Real QPU jobs routinely sit 1–5 minutes in queue (`ibm_fez` 10Q took `3m05s`), and GPU scaling requires dedicated CUDA VRAM — incompatible with free-tier serverless functions and our strict `$0` hosting budget.
  3. **Crowded funded incumbents:** qBraid, Strangeworks, Classiq, IBM Quantum Platform, and Kipu Quantum Hub already own hosted multi-vendor BYOK dashboards.
- **Role of the Website (`https://pravaha-q.vercel.app`):** Keep it permanently as a **zero-login, 15-second trust showcase & deterministic browser playground** that proves the math and hardware results, then routes users to local CLI / Python / agent execution.

### B. Where PravahaQ Has a Real Agent-Era Wedge (Gated Next Build)
- **Do NOT duplicate generic circuit MCPs:** IBM's official `Qiskit/mcp-servers` and `openquantum-mcp` already cover generic circuit creation, transpiling, and raw OpenQASM submission.
- **PravahaQ's durable wedge:** Frontier coding agents (Claude Code, Antigravity, Cursor, Codex) struggle to reliably derive and verify:
  1. Exact 3-body HUBO -> Ising reductions and slack-free unbalanced inequality penalties,
  2. Analytical AGP / `BF-DCQO` / reverse-mode adjoint `MultistagePCE` solvers,
  3. **Deterministic verification & MILP feasibility repair** (proved live on `ibm_fez` 10Q: validator post-selection cut operational cost `-37.0%` vs. blind `argmin(E_ising)`),
  4. **Safe QPU execution guards** (`0`-shot `--dry-run`, single-register measurement, big-endian decoding, hard shot caps, CRN auto-redaction).
- **Local-first solves both GPU and API keys automatically:** Running locally via CLI or a local MCP server uses the researcher's own `.env` credentials and their own local/lab/cloud GPU — zero BYOK trust risk and `$0` hosting cost.
- **Concrete Agent-Native Roadmap (ONLY build if Validation Gate passes):**
  1. Publish `pravaha-q` to PyPI (`pip install pravaha-q` / `uvx pravaha-q demo`).
  2. Add consistent `--json` output across all CLI subcommands (`demo`, `benchmarks`, `doctor`, `optimize`, `compile`) with clean exit codes.
  3. Ship a thin local **PravahaQ MCP Server** + `SKILL.md` exposing 5 deterministic tools (`compile_hubo`, `solve_hubo`, `validate_and_repair`, `dry_run_qpu`, `benchmark_gpu_crossover`).

### C. Pre-Committed Validation Gate (Before Writing Any New Code)
- **Test:** Send a short, zero-hype technical DM to **8–10 quantum researchers / Qiskit Advocates** asking whether a local CLI / MCP tool for 3-body HUBO + PCE + BF-DCQO with deterministic validation fits their real workflow.
- **Decision Threshold:**
  - **If `>= 3 / 8` replies say "yes, I'd try this in my Python / Claude Code / Cursor workflow":** Execute the PyPI + `--json` CLI + local MCP Server / `SKILL.md` batch (~1–2 days).
  - **If `< 3 / 8` replies confirm workflow pull (e.g., "cool benchmarks, we keep custom scripts in-house"):** Do **not** build an MCP server or SaaS wrapper. Package the cross-vendor IBM/IQM + Tesla T4 results as a clean arXiv-style technical report + LinkedIn teardown flagship and reallocate engineering hours to the next highest-EV project.

---

## 2. Verified Evidence Ledger (All Numbers Traced to Committed Artifacts)

| Claim | Exact Measured Value | Committed Artifact |
| :--- | :--- | :--- |
| **IBM Heron r2 `ibm_marrakesh` (6Q)** | Job `dcbrknco36ts73d685m0`, `512` shots, `108` 2Q / depth `241`, raw valid optimal `"010101"` (`24/512 = 4.69%`), `F = 7.167322`, `hamming = 0` | `experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json` |
| **IQM Resonance `garnet` (6Q)** | Job `01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, `91` 2Q / depth `145` (`-39.8%` depth vs. heavy-hex), **#1 mode** `"010101"` (`24/256 = 9.38%`), `F = 7.167322`, `hamming = 0` | `experiments/results/qpu_runs/iqm_smoke_garnet_20261208T083351Z.json` |
| **IBM Heron r2 `ibm_fez` (10Q coupled 2-mode)** | Job `dcd696co4aoc73fh4c60`, `1,024` shots, `188` 2Q / depth `328`, `108/1024` (`10.55%`) raw feasible shots vs. `26/1024` (`2.54%`) uniform random (**`4.15x` enrichment**); directly sampled exact global optimum `"0101011001"` (`F = 6.367322`, `4` shots); validator post-selection cut cost **`-37.0%`** vs. blind `argmin(E_ising)` + repair (`10.107 -> 6.367`) | `experiments/results/qpu_runs/qpu_smoke_least_busy_20261210T083928Z.json` |
| **Tesla T4 `BF-DCQO` Scaling** | `N=22` 3-seed mean `1.46 +/- 0.01s` (`23.67x` vs. Xeon `34.57s`, `0.68%` CV); `N=24` `6.50 +/- 0.07s`; `N=26` `29.76s` (`67.11M` amps); `N=27` **`63.23s`** (`134.22M` amps, `8.50 GiB` pool) | `experiments/results/tyrone_runs_batch2/multiseed_t4_variance.json`, `batch3_gpu_stretch.json` |
| **Tesla T4 3-Body Portfolio HUBO** | `16A` (`5` triads): `3.51x` (`0.78s` vs `2.73s`); `20A` (`6` triads, `1.05M` amps): **`13.99x`** (`2.74s` vs `38.36s`); `24A` (`8` triads, `16.78M` amps): **`38.80s`** (`1.06 GiB` pool), all valid budgets | `experiments/results/tyrone_runs_batch2/batch5_portfolio_and_mps_stretch_gpu.json` |
| **Tesla T4 Dense-MPS Crossover** | CPU faster at `chi <= 32`; T4 faster at `chi >= 64` (`22.03x` at `N=16, chi=128`: `15.15s` vs `333.79s`); scales to `N=16, chi=192` (`31.91s`) and `N=20, chi=128` (`68.60s`) | `experiments/results/tyrone_runs_batch2/summary.json`, `batch3_gpu_stretch.json`, `batch5_portfolio_and_mps_stretch_gpu.json` |
| **Honest Limitations (Always Include)** | CPU beats T4 for `N <= 12` / `chi <= 32`; ZNE cuts bias `73.1%` at `p_2q = 0.001` but saturates at `p_2q = 0.035`; on `84V/7Q` SA (`101.692`) still edges PCE (`103.952`); current QPU runs (`6Q`–`10Q`) are hardware validation, not quantum advantage over classical MILP; diagonal HUBO only (not non-diagonal VQE chemistry). | `experiments/results/tyrone_runs/summary.json`, `experiments/results/tyrone_runs_batch2/summary.json` |

---

## 3. Ready-to-Send Outreach Drafts (Human Approval Required Before Sending)

### Draft A — Direct Message to Quantum Researchers / Qiskit Advocates (LinkedIn / Email)

> Hi [Name] — I saw your work on [specific paper / Qiskit repo / optimization topic] and wanted to ask a quick, blunt technical question.
>
> I built an open-source 3-body HUBO + counterdiabatic (`BF-DCQO`) / Pauli Correlation Encoding (`PCE`) / GPU-MPS benchmarking engine called PravahaQ, and ran it live on both IBM Heron r2 (`ibm_marrakesh` 6Q + `ibm_fez` 10Q) and IQM Garnet (6Q).
>
> One concrete hardware result surprised me on the 10-qubit coupled `ibm_fez` run (1,024 shots, depth 328): raw shots had a 4.15x feasibility enrichment over random (10.55% vs 2.54%) and sampled the exact global optimum, but under unbalanced penalties an infeasible bitstring sat lower in Ising energy than the true optimum — so filtering raw shots through an independent feasibility validator beat blind `argmin(E_ising)` + repair by 37% in operational cost.
>
> Repo: https://github.com/Pushkar0997/PravahaQ  
> Live overview & hardware artifacts: https://pravaha-q.vercel.app
>
> Genuine question (no pitch): if you benchmark QUBO/HUBO or PCE/DCQO workflows, would a local CLI or MCP tool that handles 3-body HUBO compilation, deterministic feasibility validation, and shot-guarded IBM/IQM dry-runs actually be useful in your day-to-day workflow — or do you prefer keeping custom scripts in-house? Even a 1-line "not useful because X" helps a lot.

### Draft B — Qiskit Community / Discord / Slack Feedback Post

> Built an open-source 3-body HUBO + `BF-DCQO` / `Multistage PCE` / `MPS` optimization & benchmarking engine (`PravahaQ`) and ran cross-vendor hardware validation across IBM Heron r2 (`ibm_marrakesh` 6Q, `ibm_fez` 10Q) and IQM Garnet (6Q), plus Tesla T4 GPU scaling up to 27Q statevectors and 24-asset 3-body portfolio HUBOs.
>
> Three concrete empirical findings (all raw JSON job logs & IDs committed):
> 1. **Topology depth impact (6Q identical IR):** IQM Garnet (square-lattice) compiled 39.8% shallower than `ibm_marrakesh` (heavy-hex) (depth 145 / 91 2Q vs. 241 / 108 2Q), pushing the exact optimal bitstring `"010101"` to the #1 raw mode (9.38% vs. 4.69%).
> 2. **10Q `ibm_fez` unbalanced-penalty trap:** Raw hardware achieved 4.15x feasibility enrichment (10.55% vs 2.54% random) and sampled the exact global optimum (`F = 6.367`), but an infeasible state had lower Ising energy (`3.09` vs `6.04`) — so validator-filtered post-selection cut cost 37% vs. blind `argmin(E_ising)` + MILP repair.
> 3. **GPU vs. CPU crossover:** Tesla T4 is *slower* than Xeon CPU for `N <= 12` `BF-DCQO` and `chi <= 32` MPS due to launch overhead, then hits `23.67x` at `N=22` (3-seed mean `1.46s`) and `22.03x` dense-MPS at `N=16, chi=128`.
>
> Repo (3-sec local tour via `pravaha-q demo`): https://github.com/Pushkar0997/PravahaQ  
> Interactive overview + hardware proof: https://pravaha-q.vercel.app
>
> Looking for blunt critique from Qiskit folks: what's broken, missing, or unconvincing here — and would packaging this as a PyPI CLI + local MCP server for coding agents actually save you time, or is it better kept as a reference benchmark repo?

### Draft C — Stage-2 LinkedIn Technical Breakdown (Hold Until After 5–8 Researcher Replies!)

> I ran the same constrained 3-body HUBO quantum optimization circuit on two different superconducting QPU architectures — IBM Heron r2 (156Q heavy-hex) and IQM Garnet (20Q square-lattice) — then scaled up to 10 qubits on `ibm_fez` and 27 qubits on a single Tesla T4 GPU.
>
> Four numbers from the raw logs that changed how I think about near-term quantum optimization:
>
> 1. **Connectivity beats raw qubit count on small dense circuits.** On the exact same 6-qubit Paulihedral-compiled BF-DCQO circuit, IQM Garnet's square lattice cut transpiled depth by 39.8% compared to IBM heavy-hex (depth 145 / 91 2Q gates vs. 241 / 108 2Q gates), lifting the exact global optimum `"010101"` from 4.7% (`ibm_marrakesh`, 512 shots) to the #1 measured mode at 9.4% (`garnet`, 256 shots).
> 2. **Unbalanced penalties can misrank feasible solutions on real 10Q silicon.** Scaling to 10 qubits on `ibm_fez` (1,024 shots, depth 328), raw hardware sampled 4.15x more feasible states than random guessing (10.55% vs. 2.54%) and hit the exact global optimum (`F = 6.367`). Yet an infeasible bitstring sat lower in Ising energy (`3.09` vs. `6.04`) — meaning blind `argmin(E_ising)` + MILP repair gave `F = 10.11`, while filtering raw QPU shots through an independent validator first recovered the exact optimum (`-37.0%` cost).
> 3. **GPUs lose at small quantum sizes.** On our Tesla T4 vs. 96-core Xeon node, CPU beats GPU for `N <= 12` statevectors and `chi <= 32` MPS tensor networks because of kernel/cuSOLVER launch overhead. Once bond dimension crosses `chi >= 64` or `N >= 16`, the T4 pulls ahead to 22.03x (`N=16, chi=128` dense-MPS), 23.67x (`N=22` 3-seed mean `1.46s`), 13.99x on 20-asset 3-body portfolio HUBOs (scaling to 24 assets / 16.78M states in 38.8s), and 27 qubits (134.2M states) in 63.2s.
> 4. **Honest limits:** Richardson ZNE cut depolarizing bias by 73.1% at `p_2q = 0.001` but saturated at `p_2q = 0.035`; classical simulated annealing still edges our compressed 7-qubit PCE solver on 84-variable instances (`101.69` vs `103.95`); and 6–10Q hardware runs are end-to-end validation, not quantum advantage over classical MILP.
>
> Everything — raw IBM/IQM job IDs (`dcbrknco36ts73d685m0`, `01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `dcd696co4aoc73fh4c60`), GPU JSON logs, 78 passing tests, and a 3-second local CLI demo (`pravaha-q demo`) — is open source:
>
> Repo: https://github.com/Pushkar0997/PravahaQ  
> Interactive Playground & Hardware Proof: https://pravaha-q.vercel.app
>
> If you work on QUBO/HUBO, PCE, or counterdiabatic optimization, I'd value blunt feedback on the 10Q validator-post-selection result and what benchmark would actually matter in your workflow.

---

## 4. Researcher Outreach Log (Target: `>= 3 / 8` Workflow-Pull Replies)

| # | Date | Person / Community | Channel | Replied? | Key Critique / Workflow Pull? (`Yes` / `No`) |
| :-: | :--- | :--- | :--- | :-: | :--- |
| 1 | 2026-12-15 | **Raja Singh** (C-DAC Bengaluru — HPC Quantum Accelerators / Qniverse) | LinkedIn 1st DM | Pending | |
| 2 | 2026-12-15 | **Dr. Anthony Wilkie** (Vibrint — Constrained QAOA Researcher) | LinkedIn 1st DM | Pending | |
| 3 | 2026-12-15 | **Dr. Joseph Doetsch** (Lufthansa Industry Solutions — Optimization & Quantum Lead) | LinkedIn 1st DM | Pending | |
| 4 | 2026-12-15 | **Serhii Barskyi** (DeepNoesa — QUBO/HUBO, Qiskit & Smart-Grid) | LinkedIn 1st DM | Pending | |
| 5 | 2026-12-15 | **Kadiyam Hari Venkat** (Quantum AI Global — QAOA, Tensor Networks & IBM QPU) | LinkedIn 1st DM | Pending | |
| 6 | 2026-12-15 | **Dr. Amira Abbas** (Google Quantum AI — Quantum Optimization) | LinkedIn 1st DM | Pending | |
| 7 | 2026-12-15 | **Kavitha Yogaraj** (IBM Quantum — Hybrid Optimization & Qiskit Advocate) | LinkedIn 1st DM | Pending | |
| 8 | 2026-12-15 | **Dr. Nathan Baker** (Microsoft Quantum — Partner, Quantum Applications / HPC) | LinkedIn 1st DM | Pending | |
| 9 | 2026-12-15 | **Dr. Hakan Doga** (IonQ, ex-IBM — Cross-Hardware Quantum Optimization) | LinkedIn 1st DM | Pending | |
| 10 | 2026-12-15 | **Dr. Fedor Šimkovic** (IQM Quantum Computers — Head of Algorithms & Applications) | LinkedIn 1st DM | Pending | |
