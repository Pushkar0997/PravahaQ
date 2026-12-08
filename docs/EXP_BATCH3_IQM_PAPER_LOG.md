# Batch 3 Experiment Log — IQM Multi-QPU Adapter & Paper Figure 10

- **Branch:** `exp/batch3-iqm-qpu-and-paper-fig10` (branched off `origin/main` @ `11d7d09`)
- **Author:** Pushkar Kumar
- **Scope:** Opt-in IQM Resonance superconducting QPU adapter (`iqm_garnet`), shot-guarded smoke CLI, Figure 10 (`fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu`) wired into `paper/build_paper_and_figures.py` and `paper/main.tex`, plus comprehensive mocked unit tests and numerical cross-checks.

---

## 1. Deliverables Implemented

1. **`src/pravaha_q/solvers/iqm_runtime_hardware.py`**
   - Opt-in `IQMRuntimeHardwareSession` mirroring `IBMRuntimeHardwareSession`:
     - Reads credentials from `api_token`, `IQM_TOKEN`, or `IQM_API_Key`.
     - Defaults: `server_url="https://resonance.meetiqm.com/"`, `quantum_computer="garnet"`, `live_hardware=False`, `max_shots_cap=2048`, `allow_simulator_fallback=False`.
     - `inspect_backend()` connects via `iqm.qiskit_iqm.IQMProvider` and reports `backend_name`, `num_qubits`, `operation_names`, and `coupling_edges` with **0 credits / 0 shots consumed**.
     - Live path (`live_hardware=True`): enforces `1 <= shots <= max_shots_cap`, compiles canonical `QuantumCircuitIR` via `compile_paulihedral_schedule(..., topology="planar_grid")`, applies single-register `qc.measure(range(n), range(n))`, transpiles for the IQM backend, submits via `backend.run(transpiled_qc, shots=self.shots)`, reverses little-endian Qiskit counts to PravahaQ big-endian, returns `ExecutionMode.HARDWARE` (`is_fallback=False`, `job_id`), and redacts/never leaks the API token.
2. **`experiments/run_iqm_qpu_smoke.py`**
   - Defaults to `--dry-run` (0 IQM credits consumed).
   - Blocks `--submit` without `--confirm-live-qpu` (exit code `2`).
   - Saves sanitized live QPU JSON artifacts to `experiments/results/qpu_runs/`.
3. **`paper/build_paper_and_figures.py` & `paper/main.tex`**
   - Added `generate_fig10_batch2_dense_mps_and_live_ibm_qpu(output_dir=None)` reading 100% live from committed Batch 2 Tyrone GPU artifacts (`experiments/results/tyrone_runs_batch2/summary.json`, `bfdcqo_n24_gpu.json`, `bfdcqo_n26_gpu.json`) and live IBM Heron r2 QPU artifact (`experiments/results/qpu_runs/qpu_smoke_least_busy_20261208T080557Z.json`).
   - Strict Navy (`#0F172A`), Teal (`#0D9488`), Amber (`#D97706`), Crimson (`#DC2626`) palette (zero purple/violet).
   - Wired Figure 10 into `build_complete_research_paper_pdf` / `main()` and added an evidence-checked subsection in `paper/main.tex` citing:
     - Dense-MPS $N=16$: `5.59x` at $\chi=64$ and **`22.03x`** at $\chi=128$ (`15.15s` vs `333.79s` CPU, identical best energy `-22.0112`).
     - On-device `xp` BF-DCQO (`complex64`): **`21.33x`** at $N=22$ (`1.62s`), `6.46s` at $N=24$, and **`29.76s`** at $N=26$ (`67.11M` amplitudes, `4.25 GiB` pool VRAM).
     - Adjoint L-BFGS-B `MultistagePCEEncoder`: #1 on 5-seed `48V/6Q` with mean cost **`67.720`** (`100.0%` feasibility).
     - Live IBM Heron r2 (`ibm_marrakesh`, job `dcbrknco36ts73d685m0`, `512` shots): raw valid optimal schedule `"010101"` (`24` counts), operational cost **`F(x) = 7.167`** (`7.167322`), `hamming_distance = 0`.
4. **`tests/unit/test_iqm_adapter_and_batch3_paper.py`**
   - 7 unit tests verifying mocked `IQMProvider` 0-credit inspection, token redaction, live single-register `measure`, big-endian count reversal, `max_shots_cap` guard, CLI dual-flag block, Figure 10 build into `tmp_path`, and `paper/main.tex` numerical cross-checks against committed JSONs.

---

## 2. Verification Summary

- **Full Test Suite (`python3 -m pytest -q`):** `62 passed, 1 warning in 13.25s` (all 55 baseline + 7 new Batch 3 unit tests green).
- **Linter (`python3 -m ruff check ...`):** `All checks passed!` (0 issues across all created/edited Python files).
- **Full 10-Figure + PDF Paper Build (`python3 paper/build_paper_and_figures.py`):**
  - Succeeded cleanly (`exit 0`), generating `fig10_batch2_dense_mps_n26_and_ibm_marrakesh_qpu.pdf` (`46,808 B`), `.png` (`340,322 B`), and `PravahaQ_Frontier_Research_Paper.pdf` (`140,424 B`).
  - All generated binary `.pdf` / `.png` outputs were removed prior to commit per repo policy.

---

## 3. Copy-Pasteable IQM Resonance Validation Commands

```bash
# 1. Install optional IQM Qiskit client in your local quantum venv:
pip install "iqm-client[qiskit]"

# 2. Safe 0-credit dry-run inspection (reads IQM_TOKEN or IQM_API_Key from .env):
python experiments/run_iqm_qpu_smoke.py --quantum-computer garnet --dry-run

# 3. Live IQM Garnet QPU smoke run (explicit dual-flag confirmation, 512 shots):
python experiments/run_iqm_qpu_smoke.py \
  --quantum-computer garnet \
  --shots 512 \
  --submit \
  --confirm-live-qpu
```
