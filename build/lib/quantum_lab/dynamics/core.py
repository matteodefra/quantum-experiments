"""Small-system quantum dynamics with explicit sign and tensor-order conventions.

All calculations use hbar = 1. Wire 0 is the leftmost tensor factor. Dense
matrices are deliberate educational references, limited here to eight qubits.
"""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np
from scipy.linalg import expm

IDENTITY = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)


def pauli_word(word: str) -> np.ndarray:
    """Matrix for a left-to-right string such as ``'XIZ'``."""
    if not 1 <= len(word) <= 8 or set(word) - set('IXYZ'):
        raise ValueError('Use a nonempty Pauli word on at most eight qubits.')
    result = np.array([[1.0]], dtype=complex)
    for letter in word:
        result = np.kron(result, {'I': IDENTITY, 'X': X, 'Y': Y, 'Z': Z}[letter])
    return result


def ising_terms(n_qubits: int = 4, coupling: float = 1.0,
                field: float = 0.7) -> list[np.ndarray]:
    """Return two commuting-within-block terms of an open Ising chain.

    H = -J sum_{j=0}^{n-2} Z_j Z_{j+1} - h sum_{j=0}^{n-1} X_j.
    Blocks need not commute with one another. No periodic boundary bond.
    """
    if not isinstance(n_qubits, (int, np.integer)) or not 1 <= n_qubits <= 8:
        raise ValueError('n_qubits must be an integer from one to eight.')
    if not np.isfinite([coupling, field]).all():
        raise ValueError('Hamiltonian coefficients must be finite.')
    zz = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
    xx = np.zeros_like(zz)
    for j in range(n_qubits - 1):
        word = ['I'] * n_qubits
        word[j] = word[j + 1] = 'Z'
        zz -= coupling * pauli_word(''.join(word))
    for j in range(n_qubits):
        word = ['I'] * n_qubits
        word[j] = 'X'
        xx -= field * pauli_word(''.join(word))
    return [zz, xx]


def zero_state(n_qubits: int) -> np.ndarray:
    """Computational state |0...0>, with a modest dense-simulation guard."""
    if not isinstance(n_qubits, (int, np.integer)) or not 1 <= n_qubits <= 8:
        raise ValueError('n_qubits must be an integer from one to eight.')
    state = np.zeros(2**n_qubits, dtype=complex)
    state[0] = 1
    return state


def _hamiltonian(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Hamiltonian must be a square matrix.')
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.conj().T):
        raise ValueError('Hamiltonian must be finite and Hermitian.')
    return matrix


def _state(state: np.ndarray, dimension: int) -> np.ndarray:
    state = np.asarray(state, dtype=complex)
    if state.shape != (dimension,) or not np.isfinite(state).all():
        raise ValueError('Initial state must be a finite vector of matching dimension.')
    if not np.isclose(np.linalg.norm(state), 1.0):
        raise ValueError('Initial state must have unit norm.')
    return state


def exact_evolution(hamiltonian: np.ndarray, initial_state: np.ndarray,
                    times: Sequence[float]) -> np.ndarray:
    """States exp(-i H t)|psi(0)>; one state per row. Time independent H only."""
    h = _hamiltonian(hamiltonian)
    psi = _state(initial_state, h.shape[0])
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError('times must be a finite one-dimensional sequence.')
    return np.array([expm(-1j * h * t) @ psi for t in times])


def trotter_step(terms: Sequence[np.ndarray], dt: float,
                 order: int = 2) -> np.ndarray:
    """Unitary step for first-, second-, or fourth-order product formulas.

    First order applies terms in list order, so the first term is rightmost
    in the resulting matrix. Second order applies half steps forward, then
    backward. Fourth order is Suzuki's five-stage composition of second
    order, with a negative central substep. Negative dt is supported.
    """
    if len(terms) == 0:
        raise ValueError('At least one Hamiltonian term is required.')
    matrices = [_hamiltonian(term) for term in terms]
    if any(term.shape != matrices[0].shape for term in matrices):
        raise ValueError('All terms must have the same shape.')
    if not np.isfinite(dt) or order not in (1, 2, 4):
        raise ValueError('dt must be finite; order must be 1, 2, or 4.')
    if order == 4:
        p = 1 / (4 - 4 ** (1 / 3))
        outer = trotter_step(matrices, p * dt, order=2)
        inner = trotter_step(matrices, (1 - 4 * p) * dt, order=2)
        return outer @ outer @ inner @ outer @ outer
    schedule = matrices if order == 1 else matrices + matrices[::-1]
    scale = dt if order == 1 else dt / 2
    result = np.eye(matrices[0].shape[0], dtype=complex)
    for term in schedule:
        result = expm(-1j * scale * term) @ result
    return result


def trotter_evolution(terms: Sequence[np.ndarray], initial_state: np.ndarray,
                      total_time: float, steps: int, order: int = 2) -> np.ndarray:
    """Final state after a fixed number of product-formula steps."""
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError('steps must be a positive integer.')
    step = trotter_step(terms, total_time / steps, order)
    psi = _state(initial_state, step.shape[0])
    return np.linalg.matrix_power(step, int(steps)) @ psi


def expectation(states: np.ndarray, observable: np.ndarray) -> np.ndarray:
    """Real expectation for a single vector or a stack of state vectors."""
    observable = _hamiltonian(observable)
    states = np.asarray(states, dtype=complex)
    return np.real(np.einsum('...i,ij,...j->...', states.conj(), observable, states))


def half_chain_entropy(state: np.ndarray, n_qubits: int) -> float:
    """Bipartite von Neumann entropy (bits), cut after floor(n/2) qubits."""
    if not isinstance(n_qubits, (int, np.integer)) or not 2 <= n_qubits <= 8:
        raise ValueError('Entropy demo requires two to eight qubits.')
    psi = _state(state, 2**n_qubits)
    schmidt = np.linalg.svd(psi.reshape(2**(n_qubits // 2), -1), compute_uv=False)
    probabilities = schmidt**2
    probabilities = probabilities[probabilities > 1e-15]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def qutip_evolution(hamiltonian: np.ndarray, initial_state: np.ndarray,
                    times: Sequence[float]) -> np.ndarray:
    """QuTiP sesolve states; time grid must start at t=0 and increase."""
    import qutip as qt

    h = _hamiltonian(hamiltonian)
    psi = _state(initial_state, h.shape[0])
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0 or not np.all(np.diff(times) > 0)):
        raise ValueError('Use at least two increasing finite times starting at zero.')
    result = qt.sesolve(qt.Qobj(h), qt.Qobj(psi), times,
                        options={'atol': 1e-11, 'rtol': 1e-11, 'store_states': True})
    return np.array([state.full().ravel() for state in result.states])


def dephasing_coherence(times: Sequence[float], rate: float = 0.4) -> np.ndarray:
    """<X> for |+> and L=sqrt(rate/2) Z, so coherence decays exp(-rate*t)."""
    import qutip as qt

    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0 or not np.all(np.diff(times) > 0)):
        raise ValueError('Use at least two increasing finite times starting at zero.')
    if not np.isfinite(rate) or rate < 0:
        raise ValueError('Dephasing rate must be finite and nonnegative.')
    initial = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
    result = qt.mesolve(0 * qt.sigmaz(), initial, times,
                        c_ops=[np.sqrt(rate / 2) * qt.sigmaz()], e_ops=[qt.sigmax()],
                        options={'atol': 1e-11, 'rtol': 1e-11})
    return np.asarray(result.expect[0])
