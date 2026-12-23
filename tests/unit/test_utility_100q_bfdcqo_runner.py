"""Unit tests for 100-qubit hardware-native BF-DCQO circuit builder and CLI runner."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qiskit", reason="qiskit optional quantum extra required for 100Q runner tests")
from qiskit.quantum_info import Statevector  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.run_ibm_100q_portfolio_utility import (  # noqa: E402
    SCHEMA_VERSION,
    build_offline_heron_backend,
    build_portfolio_instance,
    check_transpiled_depth_guardrail,
    transpile_and_measure_circuit,
)
from experiments.run_ibm_100q_portfolio_utility import main as cli_main  # noqa: E402
from pravaha_q.algorithms.agp_commutator import (  # noqa: E402
    compute_agp_alpha1_matrix_oracle,
)
from pravaha_q.math_engine.ising_spin_glass import IsingSpinGlass  # noqa: E402
from pravaha_q.solvers.utility_100q_bfdcqo import (  # noqa: E402
    build_hardware_native_100q_bfdcqo_circuit,
    compute_analytical_agp_alpha1_sparse,
    compute_marginals_and_bias_update,
    redact_sensitive_text,
)


def test_analytical_agp_alpha1_sparse_matches_matrix_oracle() -> None:
    """Sparse O(|h|+|J|+|K|) AGP alpha_1 matches 2^N matrix oracle to 1e-12."""
    ising = IsingSpinGlass(
        num_qubits=5,
        h_linear={0: 0.4, 1: -0.7, 2: 0.2, 3: 0.9, 4: -0.3},
        j_quadratic={(0, 1): 0.5, (1, 2): -0.8, (2, 3): 0.3, (1, 4): 0.6},
        k_cubic={(0, 1, 2): 0.45, (1, 2, 4): -0.25},
    )
    h_norm, j_norm, k_norm = ising.normalized_coefficients()
    for lam in (0.15, 0.5, 0.85):
        expected, _, _ = compute_agp_alpha1_matrix_oracle(ising, lambda_point=lam)
        actual = compute_analytical_agp_alpha1_sparse(h_norm, j_norm, k_norm, lam=lam)
        assert abs(actual - expected) < 1e-12


def test_100q_circuit_construction_and_bounded_gates() -> None:
    """100Q circuit builds with single measurement register, bounded 2Q gates, and no 2^100 blowup."""
    instance = build_portfolio_instance(num_assets=100, budget_k=35, seed=42)
    h_terms, j_terms, k_terms = instance.build_ising_terms(lagrange_mu=0.12)

    alpha1 = compute_analytical_agp_alpha1_sparse(h_terms, j_terms, k_terms, lam=0.5)
    assert math.isfinite(alpha1)
    assert alpha1 < 0.0

    qc = build_hardware_native_100q_bfdcqo_circuit(
        num_qubits=100,
        h=h_terms,
        J=j_terms,
        K=k_terms,
        bias_fields=None,
        steps=1,
        dt=0.25,
        alpha_scale=1.0,
    )
    assert qc.num_qubits == 100
    assert len(qc.cregs) == 1
    assert qc.num_clbits == 100

    op_counts = qc.count_ops()
    two_q_count = int(op_counts.get("cx", 0)) + int(op_counts.get("cz", 0))
    upper_bound = 2 * len(j_terms) + 4 * len(k_terms)
    assert 0 < two_q_count <= upper_bound


def test_initial_state_reduces_to_plus_and_respects_bias_tilt() -> None:
    """Zero bias prepares exact |+>, while positive/negative bias tilts <Z_i> accordingly."""
    qc_zero = build_hardware_native_100q_bfdcqo_circuit(
        num_qubits=2,
        h={},
        J={},
        K={},
        bias_fields={0: 0.0, 1: 0.0},
        steps=1,
    )
    qc_zero.remove_final_measurements(inplace=True)
    sv_zero = Statevector.from_instruction(qc_zero).data
    assert np.allclose(sv_zero, np.full(4, 0.5, dtype=complex), atol=1e-12)

    # Positive bias -> theta_0 < pi/2 -> higher prob of |0> (<Z_0> > 0)
    # Negative bias -> theta_1 > pi/2 -> higher prob of |1> (<Z_1> < 0)
    qc_tilt = build_hardware_native_100q_bfdcqo_circuit(
        num_qubits=2,
        h={},
        J={},
        K={},
        bias_fields={0: 5.0, 1: -5.0},
        steps=1,
    )
    qc_tilt.remove_final_measurements(inplace=True)
    probs = Statevector.from_instruction(qc_tilt).probabilities_dict()
    # Qiskit key order is q1 q0
    p_q0_zero = sum(p for bitstr, p in probs.items() if bitstr[1] == "0")
    p_q1_zero = sum(p for bitstr, p in probs.items() if bitstr[0] == "0")
    expected_p_pos = math.cos((math.pi / 2.0 - 1.2) / 2.0) ** 2
    expected_p_neg = math.cos((math.pi / 2.0 + 1.2) / 2.0) ** 2
    assert abs(p_q0_zero - expected_p_pos) < 1e-9
    assert abs(p_q1_zero - expected_p_neg) < 1e-9


def test_100q_offline_heavy_hex_transpilation_shallow_depth() -> None:
    """Offline Heron r2 heavy-hex transpilation keeps 100Q depth <= 80 with zero SWAP blowup."""
    instance = build_portfolio_instance(num_assets=100, budget_k=35, seed=42)
    h_terms, j_terms, k_terms = instance.build_ising_terms(lagrange_mu=0.12)
    qc = build_hardware_native_100q_bfdcqo_circuit(
        num_qubits=100,
        h=h_terms,
        J=j_terms,
        K=k_terms,
        bias_fields={i: 0.2 if i % 2 == 0 else -0.2 for i in range(100)},
        steps=1,
        dt=0.25,
    )
    backend = build_offline_heron_backend(
        num_qubits=100,
        native_edges=instance.native_edges,
        seed=42,
    )
    _, transpiled_depth, transpiled_2q_gates = transpile_and_measure_circuit(
        qc, backend, instance.physical_layout
    )
    assert transpiled_depth <= 80
    assert transpiled_2q_gates <= 2 * len(instance.native_edges) + 4 * len(
        instance.native_triads
    )


def test_depth_guardrail_aborts_above_120() -> None:
    """Live transpiled depth guardrail allows <= 120 and raises above 120."""
    check_transpiled_depth_guardrail(80)
    check_transpiled_depth_guardrail(120)
    with pytest.raises(RuntimeError, match="transpiled_depth=121"):
        check_transpiled_depth_guardrail(121)


def test_cli_blocks_submit_without_confirm_live_qpu(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dual-flag gate: --submit without --confirm-live-qpu exits with code 2."""
    rc = cli_main(["--submit", "--shots", "1024"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "--confirm-live-qpu" in captured.err


def test_cli_rejects_shots_exceeding_max_shots_cap(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Shot budget guardrail rejects --shots > --max-shots-cap and --shots <= 0."""
    rc_over = cli_main(["--dry-run", "--shots", "8192", "--max-shots-cap", "4096"])
    captured_over = capsys.readouterr()
    assert rc_over == 2
    assert "max-shots-cap" in captured_over.err

    rc_zero = cli_main(["--dry-run", "--shots", "0"])
    assert rc_zero == 2


def test_redact_sensitive_text_strips_crns_and_tokens_preserves_bitstrings() -> None:
    """CRNs and IBM API tokens are stripped while 100-bit binary strings remain intact."""
    bitstring_100 = ("0101100100" * 10)
    raw = (
        "Failed auth for crn:v1:bluemix:public:quantum-computing:us-east:a/abc123def456:"
        "12345678-1234-1234-1234-1234567890ab:: with IBM_QUANTUM_TOKEN=AbCdEf1234567890_XyZ9876543210 "
        f"Bearer SecretToken9876543210XYZ and bitstring={bitstring_100}"
    )
    redacted = redact_sensitive_text(raw)
    assert "crn:v1:" not in redacted
    assert "AbCdEf1234567890_XyZ9876543210" not in redacted
    assert "SecretToken9876543210XYZ" not in redacted
    assert "[REDACTED_CRN]" in redacted
    assert "[REDACTED_TOKEN]" in redacted
    assert bitstring_100 in redacted


def test_marginals_bias_field_and_lagrange_update_direction() -> None:
    """Endianness reversal, <Z_i> sign, bias_fields damping, and next_mu direction."""
    # Qiskit little-endian "0011" -> big-endian "1100" (q0=1, q1=1, q2=0, q3=0; k=2)
    counts_high_k = {"0111": 80, "0011": 20}  # big-endian: "1110" (k=3), "1100" (k=2)
    res_high = compute_marginals_and_bias_update(
        counts=counts_high_k,
        num_qubits=4,
        budget_k=2,
        current_mu=0.10,
        damping=0.65,
        mu_step=0.05,
    )
    # mean_k = 0.8 * 3 + 0.2 * 2 = 2.8 > budget_k=2 -> next_mu must increase
    assert abs(res_high["mean_k"] - 2.8) < 1e-9
    assert abs(res_high["exact_k_rate"] - 0.2) < 1e-9
    assert abs(res_high["exact_k_rate_pct"] - 20.0) < 1e-9
    assert res_high["next_mu"] > 0.10
    assert abs(res_high["next_mu"] - (0.10 + 0.05 * (2.8 - 2.0))) < 1e-9

    # Big-endian qubit 0 is always '1' -> <Z_0> = -1.0 -> bias_fields[0] = -0.65
    # Big-endian qubit 3 is always '0' -> <Z_3> = +1.0 -> bias_fields[3] = +0.65
    assert abs(res_high["magnetizations"][0] - (-1.0)) < 1e-9
    assert abs(res_high["magnetizations"][3] - 1.0) < 1e-9
    assert abs(res_high["bias_fields"][0] - (-0.65)) < 1e-9
    assert abs(res_high["bias_fields"][3] - 0.65) < 1e-9

    # Low cardinality case: mean_k < budget_k -> next_mu must decrease
    counts_low_k = {"0001": 100}  # big-endian "1000" (k=1 < budget_k=2)
    res_low = compute_marginals_and_bias_update(
        counts=counts_low_k,
        num_qubits=4,
        budget_k=2,
        current_mu=0.10,
        damping=0.65,
        mu_step=0.05,
    )
    assert res_low["next_mu"] < 0.10
    assert abs(res_low["next_mu"] - (0.10 + 0.05 * (1.0 - 2.0))) < 1e-9


def test_cli_dry_run_end_to_end_schema_and_zero_shots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Offline --dry-run produces exact v1 schema, 2 iterations, 0 shots, and shallow depth."""
    rc = cli_main(
        [
            "--dry-run",
            "--num-assets",
            "100",
            "--budget-k",
            "35",
            "--iterations",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["execution_mode"] == "DRY_RUN"
    assert payload["num_qubits"] == 100
    assert payload["budget_k"] == 35
    assert len(payload["iterations"]) == 2
    for idx, it in enumerate(payload["iterations"]):
        assert it["iteration"] == idx
        assert it["shots"] == 0
        assert it["transpiled_depth"] <= 80
        assert len(it["repaired_best_bitstring"]) == 100
        assert it["repaired_best_bitstring"].count("1") == 35

    for key in (
        "uniform_random",
        "greedy_return_to_vol",
        "simulated_annealing",
        "highs_linearized_milp",
    ):
        assert key in payload["classical_baselines"]

    saved_files = list(tmp_path.glob("utility_100q_*.json"))
    assert len(saved_files) == 1
