"""
Realistic NISQ Noise Models (Thermal T1/T2 Relaxation, Gate Depolarization & Readout)
=====================================================================================
Simulates hardware-calibrated 1Q/2Q gate depolarizing channels scaled by ZNE folding
factor, T1/T2 thermal decoherence damping, and per-qubit readout confusion matrices
via O(N * 2^N) tensor-axis contractions (never allocating a dense 2^N x 2^N matrix).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QPUCalibrationProfile:
    """Hardware noise telemetry parameters."""

    t1_us: float = 215.0
    t2_us: float = 168.0
    gate_1q_error: float = 0.00024
    gate_2q_error: float = 0.00180
    readout_error: float = 0.00850


def apply_depolarizing_noise_to_probs(
    probs: np.ndarray, num_qubits: int, error_rate: float = 0.015
) -> np.ndarray:
    """Mix ideal probability vector with uniform depolarizing noise channel."""
    dim = probs.shape[0]
    uniform = np.ones(dim, dtype=np.float64) / dim
    return np.asarray((1.0 - error_rate) * probs + error_rate * uniform, dtype=np.float64)


def apply_hardware_noise_channel(
    ideal_probs: np.ndarray,
    num_qubits: int,
    num_1q_gates: int,
    num_2q_gates: int,
    profile: QPUCalibrationProfile,
    zne_scale_factor: float = 1.0,
    circuit_duration_us: float | None = None,
    readout_asymmetry: float = 0.0,
) -> np.ndarray:
    """
    Apply a hardware-calibrated NISQ noise channel to an ideal computational-basis
    probability distribution `ideal_probs` of length 2^num_qubits.

    Channel stages (all O(N * 2^N) time and O(2^N) memory):
      1. Depth- and ZNE-scaled 1Q/2Q gate depolarizing fidelity damping:
         F_gate = (1 - e_1q)^(c * N_1q) * (1 - e_2q)^(c * N_2q)
      2. T2 transverse dephasing damping toward the maximally mixed state:
         F_t2 = exp(-t_eff / T2)
      3. Per-qubit T1 amplitude relaxation (|1> -> |0>) composed with symmetric or
         asymmetric readout confusion matrix M_ro, contracted along each qubit axis
         in O(N * 2^N) via `np.tensordot` (never building a 2^N x 2^N matrix).

    Guarantees:
      - Returns a valid probability simplex (>= 0, sums to 1.0 within 1e-12).
      - Reduces identically to `ideal_probs` when all error rates are 0.0.
      - Increases noise monotonically as `zne_scale_factor` increases (e.g. 1 -> 3 -> 5).
    """
    if num_qubits < 1:
        raise ValueError(f"num_qubits must be >= 1, got {num_qubits}.")
    if zne_scale_factor < 0.0:
        raise ValueError(
            f"zne_scale_factor must be >= 0.0, got {zne_scale_factor}."
        )

    probs = np.asarray(ideal_probs, dtype=np.float64).ravel()
    expected_dim = 1 << num_qubits
    if probs.shape[0] != expected_dim:
        raise ValueError(
            f"Expected ideal_probs length {expected_dim} for {num_qubits} qubits, "
            f"got {probs.shape[0]}."
        )

    probs = np.clip(probs, 0.0, None)
    total_mass = float(np.sum(probs))
    if total_mass <= 0.0:
        raise ValueError("ideal_probs must have strictly positive total probability.")
    probs = probs / total_mass

    e1 = float(np.clip(profile.gate_1q_error, 0.0, 1.0))
    e2 = float(np.clip(profile.gate_2q_error, 0.0, 1.0))
    r_err = float(np.clip(profile.readout_error, 0.0, 0.5))

    eff_1q = max(int(num_1q_gates), 0) * float(zne_scale_factor)
    eff_2q = max(int(num_2q_gates), 0) * float(zne_scale_factor)

    # Zero-noise fast path when all error rates vanish and no explicit duration is forced
    if (
        e1 == 0.0
        and e2 == 0.0
        and r_err == 0.0
        and (circuit_duration_us is None or circuit_duration_us <= 0.0)
    ):
        return probs.copy()

    # 1. Gate depolarizing survival fidelity
    if (e1 >= 1.0 and eff_1q > 0.0) or (e2 >= 1.0 and eff_2q > 0.0):
        f_gate = 0.0
    else:
        log_f = 0.0
        if eff_1q > 0.0 and e1 > 0.0:
            log_f += eff_1q * math.log1p(-e1)
        if eff_2q > 0.0 and e2 > 0.0:
            log_f += eff_2q * math.log1p(-e2)
        f_gate = math.exp(log_f)

    # 2. Effective circuit duration (scaled by ZNE folding) & T1/T2 thermal decoherence
    if circuit_duration_us is not None:
        t_eff_us = max(float(circuit_duration_us), 0.0) * float(zne_scale_factor)
    else:
        # Typical superconducting gate durations: ~35 ns (1Q), ~300 ns (2Q), amortized by parallelism
        parallel_width = max(num_qubits // 2, 1)
        t_eff_us = (0.035 * eff_1q + 0.300 * eff_2q) / parallel_width

    if t_eff_us > 0.0 and math.isfinite(profile.t2_us) and profile.t2_us > 0.0:
        f_t2 = math.exp(-t_eff_us / float(profile.t2_us))
    else:
        f_t2 = 1.0

    survival = float(np.clip(f_gate * f_t2, 0.0, 1.0))
    uniform_val = 1.0 / float(expected_dim)
    noisy = survival * probs + (1.0 - survival) * uniform_val

    # 3. Per-qubit T1 relaxation + readout confusion matrix in O(N * 2^N)
    if t_eff_us > 0.0 and math.isfinite(profile.t1_us) and profile.t1_us > 0.0:
        gamma_t1 = float(np.clip(1.0 - math.exp(-t_eff_us / float(profile.t1_us)), 0.0, 1.0))
    else:
        gamma_t1 = 0.0

    asym = float(np.clip(readout_asymmetry, -0.5, 0.5))
    p_0_to_1 = float(np.clip(r_err * (1.0 - asym), 0.0, 0.5))
    p_1_to_0 = float(np.clip(r_err * (1.0 + asym), 0.0, 0.5))

    if gamma_t1 > 0.0 or p_0_to_1 > 0.0 or p_1_to_0 > 0.0:
        m_t1 = np.array(
            [[1.0, gamma_t1], [0.0, 1.0 - gamma_t1]],
            dtype=np.float64,
        )
        m_ro = np.array(
            [[1.0 - p_0_to_1, p_1_to_0], [p_0_to_1, 1.0 - p_1_to_0]],
            dtype=np.float64,
        )
        m_single = m_ro @ m_t1  # 2x2 column-stochastic transition matrix

        tensor = noisy.reshape((2,) * num_qubits)
        for q in range(num_qubits):
            tensor = np.tensordot(m_single, tensor, axes=([1], [q]))
            tensor = np.moveaxis(tensor, 0, q)
        noisy = tensor.reshape(expected_dim)

    noisy = np.clip(noisy, 0.0, None)
    noisy_sum = float(np.sum(noisy))
    if noisy_sum <= 0.0:
        return np.full(expected_dim, uniform_val, dtype=np.float64)
    return noisy / noisy_sum
