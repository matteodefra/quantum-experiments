"""Physics checks: phase coherence, every single error, degeneracy, and CSS algebra."""
import numpy as np
import pytest
from quantum_lab.qec import (
    CSSCode, CSSLookupDecoder, RowSpace, rank, shor_code, five_qubit_code,
    apply_pauli, single_pauli_errors, shor_circuit_state, steane_code,
    rotated_surface_code, hypergraph_product, repetition_checks, simulate_code_capacity,
)
from quantum_lab.qec.stabilizer import pauli_bits


def test_reject_phase_inconsistent_redundant_stabilizers():
    from quantum_lab.qec import StabilizerCode

    code = shor_code()
    # This positive Pauli is minus a product of existing stabilizers. Binary
    # rank alone cannot detect the incompatible +1 eigenvalue constraint.
    with pytest.raises(ValueError, match="independent"):
        StabilizerCode(code.name, (*code.generators, "YYXXXXIII"),
                       code.logical_x, code.logical_z)


@pytest.mark.parametrize("factory", [shor_code, five_qubit_code])
def test_all_single_paulis_preserve_logical_information(factory):
    code = factory()
    inputs = [np.array([1, 0]), np.array([0, 1]), np.array([1, 1])/np.sqrt(2),
              np.array([1, 1j])/np.sqrt(2), np.array([np.cos(.413), np.exp(.721j)*np.sin(.413)])]
    for amplitudes in inputs:
        state = code.encode(amplitudes)
        assert np.allclose(np.vdot(state, state), 1)
        for error in single_pauli_errors(code.n):
            corrupted = apply_pauli(state, error)
            assert code.measure_syndrome(corrupted) == code.syndrome(error)
            recovered = code.recover(corrupted)
            assert np.isclose(abs(np.vdot(state, recovered))**2, 1)


@pytest.mark.parametrize("factory", [shor_code, five_qubit_code])
def test_projective_recovery_of_coherent_single_qubit_rotation(factory):
    code = factory()
    original = code.encode([np.cos(.3), np.exp(.6j)*np.sin(.3)])
    error = "Y" + "I"*(code.n-1)
    corrupted = np.cos(.67)*original - 1j*np.sin(.67)*apply_pauli(original, error)
    with pytest.raises(ValueError, match="superposition"):
        code.measure_syndrome(corrupted)
    rng = np.random.default_rng(31)
    for _ in range(20):
        recovered, _ = code.recover_projective(corrupted, rng)
        assert np.isclose(abs(np.vdot(original, recovered))**2, 1)


def test_shor_circuit_matches_reference_encoder():
    amplitudes = np.array([np.cos(.31), np.exp(.71j)*np.sin(.31)])
    assert np.allclose(shor_circuit_state(amplitudes), shor_code().encode(amplitudes))


def test_shor_degenerate_syndromes_are_equivalent():
    code = shor_code()
    assert code.syndrome("ZIIIIIIII") == code.syndrome("IZIIIIIII")
    assert code.space.contains(pauli_bits("ZIIIIIIII") ^ pauli_bits("IZIIIIIII"))


def test_pauli_y_phase_and_endianness():
    assert np.allclose(apply_pauli([1, 0], "Y"), [0, 1j])
    assert np.allclose(apply_pauli([0, 1], "Y"), [-1j, 0])
    assert np.argmax(abs(apply_pauli([1, 0, 0, 0], "XI"))) == 2


@pytest.mark.parametrize("code", [steane_code(), rotated_surface_code(),
    hypergraph_product(repetition_checks(3), repetition_checks(3))])
def test_css_distance_and_every_single_qubit_error(code):
    assert code.k == 1
    assert code.distance_up_to(2) is None
    assert code.distance_up_to(3) == 3
    decoder = CSSLookupDecoder(code)
    for wire in range(code.n):
        for a, b in [(1, 0), (0, 1), (1, 1)]:
            x, z = np.zeros(code.n, np.uint8), np.zeros(code.n, np.uint8)
            x[wire], z[wire] = a, b
            cx, cz = decoder.decode(*code.syndrome(x, z))
            assert code.is_stabilizer(x ^ cx, z ^ cz)


def test_zero_syndrome_is_not_success():
    code = rotated_surface_code()
    x, z = np.zeros(9, np.uint8), np.zeros(9, np.uint8)
    x[[0, 3, 6]] = 1
    assert not any(np.any(s) for s in code.syndrome(x, z))
    assert code.residual_status(x, z) == "logical"
    assert code.residual_status(code.hx[0], z) == "stabilizer"


def test_hypergraph_product_dimension_for_rectangular_and_rank_deficient_seeds():
    h1 = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], np.uint8)
    h2 = repetition_checks(4)
    code = hypergraph_product(h1, h2)
    m1, n1 = h1.shape
    m2, n2 = h2.shape
    r1, r2 = rank(h1), rank(h2)
    assert code.n == n1*n2 + m1*m2
    assert code.k == (n1-r1)*(n2-r2) + (m1-r1)*(m2-r2)
    assert not np.any(code.hx @ code.hz.T % 2)


def test_hamming_hypergraph_product_every_single_error():
    h = steane_code().hx
    code = hypergraph_product(h, h)
    assert (code.n, code.k) == (58, 16)
    decoder = CSSLookupDecoder(code, max_weight=1)
    for wire in range(code.n):
        for a, b in [(1, 0), (0, 1), (1, 1)]:
            x, z = np.zeros(code.n, np.uint8), np.zeros(code.n, np.uint8)
            x[wire], z[wire] = a, b
            cx, cz = decoder.decode(*code.syndrome(x, z))
            assert code.is_stabilizer(x ^ cx, z ^ cz)


def test_noise_experiment_reproducible_with_uncertainty():
    code = rotated_surface_code()
    rows = simulate_code_capacity(code, [0, .1], shots=80, seed=123)
    assert rows == simulate_code_capacity(code, [0, .1], shots=80, seed=123)
    assert rows[0]["failures"] == 0
    assert rows[0]["high"] > 0  # Zero observed failures is not zero uncertainty.
    for row in rows:
        assert row["low"] <= row["failure_rate"] <= row["high"]


def test_validation_and_gf2_not_real_rank():
    h = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    assert rank(h) == 2 and np.linalg.matrix_rank(h) == 3
    assert RowSpace(h).contains([1, 0, 1])
    with pytest.raises(ValueError):
        CSSCode([[.5, 0]], [[0, 0]])
    with pytest.raises(ValueError):
        CSSCode([[1, 0]], [[1, 0]])
    with pytest.raises(ValueError):
        simulate_code_capacity(rotated_surface_code(), [float("nan")])
