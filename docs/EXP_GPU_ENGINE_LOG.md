# Experiment Log — GPU Tensor & Statevector Engine (`exp/gpu-tensor-statevector-engine`)

**Date:** 2026-12-07  
**Branch:** `exp/gpu-tensor-statevector-engine` (fast-forwarded to `origin/main` @ `0398e94`)  
**Scope:** Task 1 (Batch 1) — Dual-backend (`numpy` / `cupy`) array dispatch, GPU-resident + batched-sampling `MPSSimulator`, and GPU-resident `BFDCQOEngine` (`complex128` and `complex64`).

## 1. Files Created / Modified
- `src/pravaha_q/tensor_network/gpu_backend.py` (new): `ArrayBackend`, `resolve_array_backend`, `resolve_complex_dtype`, `resolve_real_dtype`, `infer_xp`, `to_numpy`, `synchronize`, `get_gpu_memory_info`. Strict zero-silent-fallback contract (`backend="cupy"` raises `RuntimeError` when CuPy/CUDA is unavailable).
- `src/pravaha_q/tensor_network/mps_simulator.py`: Added `backend`, `dtype`, `sample_batch_size`, `device_id`, and optional `array_backend` to `MPSSimulator`; kept site tensors, gate tensors, `einsum`, and `linalg.svd` resident on `xp`; vectorized `sample_bitstrings` across shot batches (`left_vecs` of shape `(B, chi)`) preserving exact Born probabilities and `O(N * chi^3 + shots * N * chi^2)` scaling; added `backend_used` and `dtype_used` to `MPSResult`.
- `src/pravaha_q/algorithms/bf_dcqo.py`: Added `backend`, `dtype`, `device_id`, and optional `array_backend` to `BFDCQOEngine`; dispatched statevector initialization, `ising.diagonal_vector()`, 1Q (`RY`, `RX`, `RZ`), 2Q (`YZ+ZY`), 3Q cyclic `YZZ`, expectation energy, and tensor-axis Z magnetizations natively on `xp`; added `backend_used` and `dtype_used` to `BFDCQOResult`.
- `tests/unit/test_gpu_mps_and_bfdcqo.py` (new): 7 unit tests covering strict `RuntimeError` for `backend="cupy"` on CPU, batched MPS sampling Born accuracy (TVD < 0.04 on `N=4, 6`), norm & truncation monotonicity, `complex64` vs `complex128` parity (`<= 1e-4`), 2-local/3-local `BFDCQOEngine` + `scipy.linalg.expm` parity (`<= 1e-12` in `complex128`, `<= 1e-4` in `complex64`), and strict `_StrictMockXP` residency verification proving zero mid-evolution drops to raw NumPy.

## 2. Local Verification Results (CPU)

### Pytest (`python3 -m pytest -q`)
```text
platform linux -- Python 3.11.2, pytest-9.2.0, pluggy-1.7.0
collected 40 items
40 passed, 1 warning in 2.02s
```
- All **33 existing tests** pass with zero regressions.
- All **7 new tests** in `tests/unit/test_gpu_mps_and_bfdcqo.py` pass (including both `complex128` and `complex64` strict mocked-`xp` residency tests).

### Lint (`ruff check`)
```text
ruff check src/pravaha_q/tensor_network/gpu_backend.py \
           src/pravaha_q/tensor_network/mps_simulator.py \
           src/pravaha_q/algorithms/bf_dcqo.py \
           tests/unit/test_gpu_mps_and_bfdcqo.py
All checks passed!
```

### Measured Local CPU Speedup: Batched vs Sequential MPS Sampling
Measured on the exact same evolved MPS tensors (`complex128`, `seed=42`, bit-for-bit identical sampled bitstring histograms between sequential and `batch_size=256`):

| Config (`N`, `chi`, `shots`) | Sequential Loop (ms) | Batched `B=256` (ms) | Speedup (`B=256`) | Batched `B=1024` (ms) | Speedup (`B=1024`) | Exact Histogram Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `N=8, chi=16, shots=2048` | 329.34 | 12.32 | **26.7x** | 11.28 | **29.2x** | Yes |
| `N=10, chi=32, shots=2048` | 425.71 | 29.51 | **14.4x** | 30.19 | **14.1x** | Yes |
| `N=12, chi=32, shots=4096` | 1047.59 | 112.40 | **9.3x** | 115.26 | **9.1x** | Yes |

## 3. Copy-Pasteable `Tyrone` Tesla T4 GPU Validation Command
Check `nvidia-smi` first to pick a free GPU, then run inside the `PravahaQ` `.venv` on `Tyrone`:

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv
CUDA_VISIBLE_DEVICES=0 uv run python - << 'EOF'
import time
import numpy as np
from pravaha_q.algorithms.bf_dcqo import BFDCQOEngine
from pravaha_q.compiler.circuit_ir import build_bf_dcqo_circuit_ir
from pravaha_q.compiler.paulihedral_router import cancel_algebraic_gates
from pravaha_q.config import BFDCQOConfig
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass
from pravaha_q.tensor_network.gpu_backend import (
    get_gpu_memory_info,
    resolve_array_backend,
    synchronize,
)
from pravaha_q.tensor_network.mps_simulator import MPSSimulator

gpu = resolve_array_backend("cupy", device_id=0)
print("Resolved GPU:", gpu.device_name, "| mem:", get_gpu_memory_info(gpu))

# 1. MPS GPU vs CPU parity & timing (N=16, chi=32, shots=4096)
n_mps = 16
ising_mps = IsingSpinGlass(
    num_qubits=n_mps,
    h_linear={i: (0.4 if i % 2 == 0 else -0.3) for i in range(n_mps)},
    j_quadratic={(i, i + 1): (0.7 if i % 2 == 0 else -0.6) for i in range(n_mps - 1)},
)
ir = cancel_algebraic_gates(build_bf_dcqo_circuit_ir(ising_mps))

for backend_name in ("numpy", "cupy"):
    for dtype_name in ("complex128", "complex64"):
        mps = MPSSimulator(
            max_bond_dim=32,
            shots=4096,
            seed=42,
            backend=backend_name,
            dtype=dtype_name,
            sample_batch_size=512,
        )
        t0 = time.perf_counter()
        tensors, trunc_err = mps.evolve_circuit(ir)
        exp_e = MPSSimulator.evaluate_ising_expectation(tensors, ising_mps)
        counts = MPSSimulator.sample_bitstrings(tensors, shots=4096, seed=42, batch_size=512)
        synchronize(mps.array_backend)
        dt = time.perf_counter() - t0
        print(
            f"[MPS N={n_mps} chi=32] backend={backend_name:5s} dtype={dtype_name:10s} | "
            f"time={dt:.3f}s | <H>={exp_e:.6f} | trunc={trunc_err:.2e} | unique={len(counts)}"
        )

# 2. BF-DCQO GPU vs CPU parity & timing (N=16, 2-local + 3-local)
n_bf = 16
ising_bf = IsingSpinGlass(
    num_qubits=n_bf,
    h_linear={i: (0.45 if i % 2 == 0 else -0.35) for i in range(n_bf)},
    j_quadratic={(i, i + 1): 0.75 for i in range(n_bf - 1)},
    k_cubic={(0, 1, 2): 0.65, (4, 5, 6): -0.55, (10, 11, 12): 0.45},
)
cfg = BFDCQOConfig(max_iterations=3)
for backend_name in ("numpy", "cupy"):
    for dtype_name in ("complex128", "complex64"):
        eng = BFDCQOEngine(config=cfg, shots=2048, seed=42, backend=backend_name, dtype=dtype_name)
        t0 = time.perf_counter()
        res = eng.run(ising_bf)
        synchronize(eng.array_backend)
        dt = time.perf_counter() - t0
        print(
            f"[BF-DCQO N={n_bf}] backend={backend_name:5s} dtype={dtype_name:10s} | "
            f"time={dt:.3f}s | <H>={res.final_expectation_energy:.6f} | best={res.best_energy:.6f}"
        )

print("Final GPU memory:", get_gpu_memory_info(gpu))
EOF
```
