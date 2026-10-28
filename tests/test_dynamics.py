"""Independent physics references and asymptotic numerical checks."""
import numpy as np
import pytest
from scipy.linalg import expm
from quantum_lab.dynamics import (
    X, Y, Z, pauli_word, ising_terms, zero_state, exact_evolution,
    trotter_step, trotter_evolution, expectation, half_chain_entropy,
    qutip_evolution, dephasing_coherence,
)


def test_rabi_sign_and_frequency():
    times = np.linspace(0, 6, 31)
    omega = 1.3
    states = exact_evolution(omega * X / 2, zero_state(1), times)
    np.testing.assert_allclose(expectation(states, Z), np.cos(omega * times), atol=2e-14)
    np.testing.assert_allclose(expectation(states, Y), -np.sin(omega * times), atol=2e-14)


def test_qutip_against_matrix_exponential():
    h = sum(ising_terms(3, 0.8, 0.45))
    times = np.linspace(0, 2, 15)
    exact = exact_evolution(h, zero_state(3), times)
    numerical = qutip_evolution(h, zero_state(3), times)
    np.testing.assert_allclose(numerical, exact, atol=2e-8)
    np.testing.assert_allclose(np.linalg.norm(numerical, axis=1), 1, atol=1e-10)


@pytest.mark.parametrize('order', [1, 2, 4])
def test_trotter_unitarity_and_commuting_exactness(order):
    terms = [0.3 * pauli_word('ZI'), -0.8 * pauli_word('IZ')]
    step = trotter_step(terms, -0.7, order)
    np.testing.assert_allclose(step.conj().T @ step, np.eye(4), atol=2e-14)
    np.testing.assert_allclose(step, expm(0.7j * sum(terms)), atol=2e-14)


@pytest.mark.parametrize('order', [1, 2, 4])
def test_trotter_convergence_order(order):
    terms = [0.8 * X, 0.4 * Z]
    target = expm(-1j * sum(terms) * 1.3)
    errors = []
    for steps in (8, 16, 32):
        u = np.linalg.matrix_power(trotter_step(terms, 1.3 / steps, order), steps)
        errors.append(np.linalg.norm(u - target, 2))
    observed = np.log2(np.array(errors[:-1]) / errors[1:])
    np.testing.assert_allclose(observed, order, atol=0.05)


def test_trotter_state_and_entropy():
    states = [zero_state(2), np.array([1, 0, 0, 1]) / np.sqrt(2)]
    np.testing.assert_allclose([half_chain_entropy(s, 2) for s in states], [0, 1], atol=1e-14)
    evolved = trotter_evolution(ising_terms(3), zero_state(3), 1.2, 12, 4)
    np.testing.assert_allclose(np.linalg.norm(evolved), 1, atol=2e-14)


def test_dephasing_rate_convention():
    times = np.linspace(0, 5, 31)
    np.testing.assert_allclose(dephasing_coherence(times, 0.4), np.exp(-0.4 * times), atol=2e-9)


def test_invalid_physics_inputs():
    with pytest.raises(ValueError):
        exact_evolution(np.array([[0, 1], [0, 0]]), zero_state(1), [0, 1])
    with pytest.raises(ValueError):
        exact_evolution(X, np.array([1, 1]), [0, 1])
    with pytest.raises(ValueError):
        qutip_evolution(X, zero_state(1), [1, 2])
    with pytest.raises(ValueError):
        trotter_evolution([X], zero_state(1), 1, 0)


def test_jax_gradients_and_fitted_parameter():
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    from quantum_lab.dynamics.differentiable import (
        excited_probability, probability_curve, exact_rabi_probability, fit_drive,
    )
    omega, detuning, time = 1.1, 0.7, 1.3
    def f(w):
        return excited_probability(w, detuning, time, steps=64)
    analytic_grad = float(jax.grad(f)(omega))
    epsilon = 1e-5
    finite_difference = float((f(omega + epsilon) - f(omega - epsilon)) / (2 * epsilon))
    np.testing.assert_allclose(analytic_grad, finite_difference, rtol=1e-7, atol=1e-8)
    times = np.linspace(0, 3.0, 21)
    observed = exact_rabi_probability(1.25, detuning, times)
    simulated = np.asarray(probability_curve(1.25, detuning, times, steps=64))
    np.testing.assert_allclose(simulated, observed, atol=2e-4)
    fit, _ = fit_drive(times, observed, detuning=detuning, initial=0.8)
    assert fit.success, fit.message
    assert abs(fit.x[0] - 1.25) < 2e-4
    assert fit.fun < 1e-8
