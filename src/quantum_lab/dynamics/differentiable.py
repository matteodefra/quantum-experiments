"""Optional JAX CPU examples: differentiate a real loss through unitary dynamics.

Import this module only after installing the project's ``jax`` extra.
Call ``jax.config.update('jax_enable_x64', True)`` at program startup for the
float64 accuracy used in the experiments. No global precision is changed here.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize


def excited_probability(omega, detuning, time, steps: int = 64):
    """Strang approximation for H=(omega X + detuning Z)/2, initial |0>.

    Real controls are differentiable; ``steps`` is a fixed positive Python int.
    The time can be a JAX tracer. Each substep is exactly unitary; finite steps
    still introduce a controllable discretization bias in the dynamics.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('steps must be a positive Python integer.')
    dt = time / steps
    half_z = jnp.array([jnp.exp(-0.25j * detuning * dt),
                        jnp.exp(0.25j * detuning * dt)])
    c, s = jnp.cos(omega * dt / 2), jnp.sin(omega * dt / 2)
    rx = jnp.array([[c, -1j * s], [-1j * s, c]])
    # JAX chooses complex128 when x64 is enabled and inputs are float64.
    state = jnp.array([1.0 + 0j, 0.0 + 0j])

    def body(_, psi):
        return half_z * (rx @ (half_z * psi))

    state = jax.lax.fori_loop(0, steps, body, state)
    return jnp.real(jnp.conj(state[1]) * state[1])


def probability_curve(omega, detuning, times, steps: int = 64):
    """Vectorized probabilities at independent final times."""
    return jax.vmap(lambda t: excited_probability(omega, detuning, t, steps))(
        jnp.asarray(times)
    )


def exact_rabi_probability(omega, detuning, times):
    """Analytic probability for constant single-qubit controls (NumPy)."""
    omega, detuning = float(omega), float(detuning)
    frequency = np.hypot(omega, detuning)
    times = np.asarray(times, dtype=float)
    if frequency == 0:
        return np.zeros_like(times)
    return (omega / frequency)**2 * np.sin(frequency * times / 2)**2


def fit_drive(times, observations, detuning: float = 0.7,
              initial: float = 0.8, steps: int = 64, maxiter: int = 60):
    """Fit positive drive in [0.2, 2.5] using exact JAX autodiff of a fixed mesh.

    Returns SciPy's OptimizeResult and the history of objective evaluations.
    This is deterministic least squares, not a statistical uncertainty estimate.
    A local optimizer can fail for long oscillatory traces or poor initialization.
    """
    times, observations = np.asarray(times, float), np.asarray(observations, float)
    if (times.ndim != 1 or len(times) == 0 or observations.shape != times.shape
            or not np.isfinite(times).all() or not np.isfinite(observations).all()
            or np.any(times < 0) or np.any((observations < 0) | (observations > 1))):
        raise ValueError('Provide matching finite times >=0 and probabilities in [0,1].')
    if not np.isfinite(detuning) or not 0.2 <= initial <= 2.5:
        raise ValueError('Use finite detuning and initial drive in [0.2, 2.5].')
    if not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError('maxiter must be positive.')
    t, y = jnp.asarray(times), jnp.asarray(observations)

    def loss(parameters):
        prediction = probability_curve(parameters[0], detuning, t, steps)
        return jnp.mean((prediction - y)**2)

    loss_grad = jax.jit(jax.value_and_grad(loss))
    history = []

    def objective(parameters):
        value, gradient = loss_grad(jnp.asarray(parameters))
        history.append(float(value))
        return float(value), np.asarray(gradient, dtype=float)

    result = minimize(objective, [initial], jac=True, method='L-BFGS-B',
                      bounds=[(0.2, 2.5)],
                      options={'maxiter': maxiter, 'ftol': 1e-14, 'gtol': 1e-10})
    return result, np.asarray(history)
