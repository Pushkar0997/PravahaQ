# PravahaQ — Repository Agent Memory & Compute Routing

## 1. Compute Tiers & Access Constraints

### Tier A — Local Laptop (Always Available)
- **Specs:** Windows, 7.77 GB RAM, 2-core / 4-thread Intel i3, no discrete GPU.
- **Allowed:** Code edits, math/logic verification, unit tests, and `<2 min` smoke tests (`python` 3.13+, `n_jobs=2`, `OMP_NUM_THREADS=2`).
- **Forbidden:** Heavy MPS/tensor-network sweeps, large benchmark matrices, or unbounded parallel test runs.

### Tier B — College GPU Server (`Tyrone`, SSH alias `college-gpu`)
- **Specs:** Ubuntu 20.04.6 LTS, 4× NVIDIA Tesla T4 (15 GiB VRAM each, Driver 580.126.09, CUDA 13.0), 96 cores (`Intel Xeon Gold 5220R @ 2.20 GHz`), ~446 GiB available RAM, 2.5 TB free on `/home`.
- **Python note:** System `/usr/bin/python3` on Ubuntu 20.04 is older than `pyproject.toml`'s `requires-python = ">=3.10"`. Use `uv` in user-space to provision Python 3.11+ into a local `.venv`.
- **Shared node note:** Other users run `llama-server` / Python workloads on the GPUs. Check `nvidia-smi` first and always pin `CUDA_VISIBLE_DEVICES=<free_gpu_id>`.
- **Access Limitation (CRITICAL):** Reachable **only on college Ethernet**. Access is intermittent (especially during holidays). Do **not** assume live access to `Tyrone` during normal sessions.
- **Credentials:** Stored locally in `C:\Users\Dell\.ssh\config` (never commit IPs, usernames, or passwords to the repo).

### Tier C — Cloud & Real QPU Pool (Remote / Off-Campus)
- **Real QPUs:** IBM Quantum (`qiskit-ibm-runtime`, configured via local `.env`) and other available QPU backends. Always confirm with Pushkar before burning QPU shots/allocations.
- **Cloud Compute:** Kaggle MCP (30h GPU / 20h TPU weekly), GitHub Codespaces, Google Colab, GitHub Actions CI.

## 2. Batch-Queue Workflow for GPU & QPU Runs
- Because `Tyrone` is only accessible on campus Ethernet and QPU time is precious, **never block off-campus progress waiting for hardware**.
- Whenever a new feature, benchmark, scaling sweep, or hardware validation needs heavy GPU (`Tyrone`) or real QPU (`IBM Quantum` / etc.) execution:
  1. Build and unit-test it cleanly with `<2 min` smoke tests locally.
  2. Append a concrete, runnable entry to `GPU_QPU_BACKLOG.md` (with exact command, target GPU/QPU, and expected output/metric).
  3. On campus visits or dedicated QPU sessions, Pushkar can execute the queued batch in one go and record observed outputs back into `GPU_QPU_BACKLOG.md` and `experiments/results/`.

## 3. Parallel Multi-Agent Branch Isolation (LaghavQ Protocol)
- **`main` is LOCKED** to the Lead Coordinator / Reviewer (audit pushes, run live GPU/QPU verifications, merge wins, update `AGENTS.md`, `GPU_QPU_BACKLOG.md`, `docs/SUMMARY_STATE.md`, and `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`).
- Parallel task agents MUST work strictly inside their assigned feature branch (`exp/<track>`) and exclusively inside the `Exclusively Owned Files` listed in `docs/NEXT_DIRECTIONS_AGENT_HANDOFF.md`.
- Every branch push MUST pass `python -m pytest -q` and `python C:\Users\Dell\.gemini\config\hooks\anti_slop_check.py <changed_files>` (`0` findings), with commits authored solely as **Pushkar Kumar** (no `Co-Authored-By:` or AI attribution).
