"""Independent invariants and analytic comparisons, including intentionally bad inputs."""
import numpy as np
import pytest
from quantum_lab.algorithms import (bell_circuit, gate_states, teleport, teleportation_branches,
    superdense, grover_probabilities, grover_prediction, phase_estimation, qpe_prediction,
    modular_multiplication, order_probabilities, recover_order, shor_factor, hhl_solve)


def test_gates_and_bell():
    for state in gate_states().values():
        assert np.isclose(np.vdot(state, state), 1)
    assert np.allclose(bell_circuit()(), np.array([1, 0, 0, 1]) / np.sqrt(2))


def test_teleport_random_complex_states_and_every_measurement_branch():
    rng = np.random.default_rng(1964)
    for _ in range(12):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.linalg.norm(psi)
        assert np.allclose(teleport(psi), np.outer(psi, psi.conj()), atol=1e-12)
        for branch in teleportation_branches(psi).values():
            assert np.isclose(branch["probability"], .25)
            assert np.isclose(abs(np.vdot(psi, branch["state"])) ** 2, 1)


@pytest.mark.parametrize("a,b", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_superdense_bit_order(a, b):
    assert np.allclose(superdense((a, b)), np.eye(4)[2 * a + b])


def test_grover_every_target_and_overrotation():
    for marked in range(8):
        for iterations in range(5):
            probabilities = grover_probabilities(3, marked, iterations)
            assert np.isclose(probabilities.sum(), 1)
            assert np.isclose(probabilities[marked], grover_prediction(3, iterations))
    assert grover_probabilities(3, 5, 2)[5] > grover_probabilities(3, 5, 3)[5]


def test_qpe_exact_off_grid_negative_and_mod_one():
    for phase in [0, .125, .375, .5, .875, .318, -.23, 1.125]:
        assert np.allclose(phase_estimation(phase, 4), qpe_prediction(phase, 4), atol=1e-12)
    assert np.argmax(phase_estimation(.375, 3)) == 3


def test_modular_permutation_and_order_spectrum():
    for modulus, a in [(15, 2), (15, 7), (21, 2)]:
        unitary = modular_multiplication(a, modulus)
        assert np.allclose(unitary.T @ unitary, np.eye(len(unitary)))
        for x in range(modulus):
            assert np.argmax(unitary[:, x]) == a * x % modulus
        for x in range(modulus, len(unitary)):
            assert unitary[x, x] == 1
    expected = np.zeros(64)
    expected[[0, 16, 32, 48]] = .25
    assert np.allclose(order_probabilities(), expected, atol=1e-12)
    assert recover_order(0, 6, 2, 15) is None
    assert recover_order(32, 6, 2, 15) is None  # 1/2 hides denominator 4
    assert recover_order(16, 6, 2, 15) == 4


def test_shor_from_seeded_measurement_and_nonproductive_base():
    for a in [2, 7]:
        result = shor_factor(a=a, seed=6)
        assert result["factors"] == (3, 5)
        assert result["attempts"][-1]["order"] == 4
    assert shor_factor(a=14)["factors"] is None
    # A single zero outcome cannot be rescued by secretly classical factoring.
    assert shor_factor(shots=1, seed=3)["factors"] is None


def test_hhl_exact_grid_complex_rhs_and_residual():
    matrix = np.array([[1.5, .5], [.5, 1.5]])
    for rhs in [[1, 0], [1, 1j], [1, -1]]:
        result = hhl_solve(matrix, rhs, precision=3)
        b = np.asarray(rhs, complex) / np.linalg.norm(rhs)
        exact = np.linalg.solve(matrix, b)
        expected_success = (.5 ** 2) * np.vdot(exact, exact).real
        assert np.isclose(result["success_probability"], expected_success)
        assert np.isclose(result["fidelity"], 1)
        assert np.isclose(result["purity"], 1)
        assert np.isclose(result["clock_zero_success"], result["success_probability"])
        assert result["direction_residual"] < 1e-12


def test_hhl_off_grid_is_reported_as_mixed():
    result = hhl_solve([[1.4, .4], [.4, 2.1]], precision=3)
    assert 0 < result["fidelity"] <= 1
    assert result["purity"] < 1 - 1e-5
    assert result["clock_zero_success"] < result["success_probability"]
    rho = result["density_matrix"]
    assert np.allclose(rho, rho.conj().T)
    assert np.isclose(np.trace(rho), 1)
    assert np.linalg.eigvalsh(rho).min() >= -1e-12


@pytest.mark.parametrize("call", [
    lambda: teleport([0, 0]), lambda: superdense((0, 2)),
    lambda: grover_probabilities(marked=8), lambda: phase_estimation(.2, 0),
    lambda: modular_multiplication(3, 15), lambda: order_probabilities(2, 15, 9),
    lambda: hhl_solve([[1, 2], [0, 1]]), lambda: hhl_solve(np.diag([0, 2])),
    lambda: hhl_solve(np.diag([1, 4]))])
def test_input_guards(call):
    with pytest.raises(ValueError):
        call()


def test_resource_depolarization_and_parameter_convention():
    from quantum_lab.algorithms.protocols import noisy_teleport
    psi = np.array([1, 2j]) / np.sqrt(5)
    for probability in [0, .2, .75, 1]:
        rho = noisy_teleport(psi, probability)
        assert np.isclose(np.vdot(psi, rho @ psi).real, 1 - 2 * probability / 3)
    assert np.allclose(noisy_teleport(psi, .75), np.eye(2) / 2)
