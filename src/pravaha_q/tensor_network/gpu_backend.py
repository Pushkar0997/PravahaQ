"""
Dual-Backend Array Dispatch Layer (NumPy CPU / CuPy CUDA GPU)
=============================================================
Provides explicit, zero-silent-fallback backend resolution for PravahaQ's
MPS tensor-network simulator and BF-DCQO statevector engine:
  - `backend="numpy"` always selects CPU NumPy.
  - `backend="cupy"` requires CuPy and an accessible CUDA GPU, raising
    `RuntimeError` immediately if unavailable (never silently falling back).
  - `backend="auto"` selects CuPy only when CuPy imports cleanly and at least
    one CUDA device is accessible; otherwise selects NumPy.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

BackendName = Literal["numpy", "cupy"]
BackendRequest = Literal["auto", "numpy", "cupy"]
ComplexDTypeName = Literal["complex128", "complex64"]

_VALID_BACKEND_REQUESTS = frozenset({"auto", "numpy", "cupy"})
_VALID_COMPLEX_DTYPES = frozenset({"complex128", "complex64"})


@dataclass(frozen=True)
class ArrayBackend:
    """Resolved numerical array backend descriptor."""

    xp: Any
    name: BackendName
    device_name: str
    is_gpu: bool
    device_id: int | None = None


def _try_resolve_cupy(device_id: int | None = None) -> tuple[ArrayBackend | None, str | None]:
    """Attempt to initialize CuPy on a CUDA device, returning `(backend, error_reason)`."""
    try:
        import cupy as cp  # type: ignore[import-not-found]
    except ImportError as exc:
        return (
            None,
            f"CuPy is not installed ({exc}). Install `cupy-cuda12x` on a CUDA host "
            "or pass `backend='numpy'` explicitly.",
        )

    try:
        device_count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:  # noqa: BLE001
        return (
            None,
            f"CuPy imported, but CUDA runtime device query failed: {exc}",
        )

    if device_count <= 0:
        return None, "CuPy imported, but no CUDA GPU devices were detected."

    if device_id is not None:
        if device_id < 0 or device_id >= device_count:
            return (
                None,
                f"Requested CUDA device_id={device_id} is out of range "
                f"(detected {device_count} device(s)).",
            )
        cp.cuda.Device(device_id).use()
        resolved_id = int(device_id)
    else:
        resolved_id = int(cp.cuda.runtime.getDevice())

    try:
        props = cp.cuda.runtime.getDeviceProperties(resolved_id)
        raw_name = props.get("name", f"CUDA:{resolved_id}")
        device_name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, (bytes, bytearray))
            else str(raw_name)
        )
    except Exception:  # noqa: BLE001
        device_name = f"CUDA:{resolved_id}"

    return (
        ArrayBackend(
            xp=cp,
            name="cupy",
            device_name=device_name,
            is_gpu=True,
            device_id=resolved_id,
        ),
        None,
    )


def resolve_array_backend(
    backend: BackendRequest = "numpy",
    device_id: int | None = None,
) -> ArrayBackend:
    """
    Resolve an `ArrayBackend` for `"numpy"`, `"cupy"`, or `"auto"`.

    Raises:
        ValueError: If `backend` is not one of `"auto"`, `"numpy"`, `"cupy"`.
        RuntimeError: If `backend="cupy"` is requested on a machine without
            CuPy or without an accessible CUDA GPU (zero silent fallback).
    """
    if backend not in _VALID_BACKEND_REQUESTS:
        raise ValueError(
            f"Unsupported backend {backend!r}. Expected one of 'auto', 'numpy', or 'cupy'."
        )

    if backend == "numpy":
        return ArrayBackend(
            xp=np,
            name="numpy",
            device_name="CPU (NumPy)",
            is_gpu=False,
            device_id=None,
        )

    cupy_backend, err = _try_resolve_cupy(device_id=device_id)
    if cupy_backend is not None:
        return cupy_backend

    if backend == "cupy":
        raise RuntimeError(
            f"Explicit backend='cupy' cannot be initialized: {err}"
        )

    # backend == "auto": cleanly select NumPy when no CUDA GPU is available
    return ArrayBackend(
        xp=np,
        name="numpy",
        device_name="CPU (NumPy)",
        is_gpu=False,
        device_id=None,
    )


def resolve_complex_dtype(xp: Any, dtype: ComplexDTypeName = "complex128") -> Any:
    """Validate and resolve complex dtype (`complex128` or `complex64`) on `xp`."""
    if dtype not in _VALID_COMPLEX_DTYPES:
        raise ValueError(
            f"Unsupported complex dtype {dtype!r}. Expected 'complex128' or 'complex64'."
        )
    return getattr(xp, dtype)


def resolve_real_dtype(xp: Any, dtype: ComplexDTypeName = "complex128") -> Any:
    """Return the matching real dtype (`float64` or `float32`) for a complex dtype on `xp`."""
    if dtype not in _VALID_COMPLEX_DTYPES:
        raise ValueError(
            f"Unsupported complex dtype {dtype!r}. Expected 'complex128' or 'complex64'."
        )
    return xp.float64 if dtype == "complex128" else xp.float32


def infer_xp(arr: Any) -> Any:
    """
    Infer the array module (`numpy`, `cupy`, or a custom Array API namespace)
    that owns `arr`, preserving device residency inside static helper methods.
    """
    if isinstance(arr, np.ndarray):
        return np
    if hasattr(arr, "__array_namespace__"):
        return arr.__array_namespace__()
    if type(arr).__module__.startswith("cupy") and "cupy" in sys.modules:
        return sys.modules["cupy"]
    return np


def to_numpy(arr: Any) -> np.ndarray:
    """Convert a NumPy, CuPy, or custom-backend array/scalar to a host NumPy array."""
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "get") and callable(arr.get):
        return np.asarray(arr.get())
    if hasattr(arr, "__cuda_array_interface__") and "cupy" in sys.modules:
        return np.asarray(sys.modules["cupy"].asnumpy(arr))
    return np.asarray(arr)


def synchronize(backend: ArrayBackend) -> None:
    """Synchronize the active CUDA stream when running on a GPU backend."""
    if not backend.is_gpu:
        return
    cuda = getattr(backend.xp, "cuda", None)
    if cuda is None:
        return
    stream = getattr(cuda, "Stream", None)
    if stream is not None and hasattr(stream, "null"):
        stream.null.synchronize()


def get_gpu_memory_info(backend: ArrayBackend) -> dict[str, float] | None:
    """
    Return current CUDA device and CuPy memory-pool usage in MiB,
    or `None` when running on a non-GPU backend.
    """
    if not backend.is_gpu:
        return None
    cuda = getattr(backend.xp, "cuda", None)
    if cuda is None or not hasattr(cuda, "runtime"):
        return None

    free_bytes, total_bytes = cuda.runtime.memGetInfo()
    mib = float(1024 * 1024)
    info: dict[str, float] = {
        "free_mb": round(float(free_bytes) / mib, 2),
        "total_mb": round(float(total_bytes) / mib, 2),
        "used_mb": round(float(total_bytes - free_bytes) / mib, 2),
    }
    if hasattr(backend.xp, "get_default_memory_pool"):
        pool = backend.xp.get_default_memory_pool()
        info["pool_used_mb"] = round(float(pool.used_bytes()) / mib, 2)
        info["pool_total_mb"] = round(float(pool.total_bytes()) / mib, 2)
    return info
