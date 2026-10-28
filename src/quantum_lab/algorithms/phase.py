"""QPE with explicit wire ordering rather than hidden bit-reversal conventions."""
import numpy as np
import pennylane as qml


def qpe_operations(unitary, estimation_wires, target_wires):
    """Queue QPE: first estimation wire is the most significant output bit.

    Targets must already contain an eigenstate or a superposition of eigenstates.
    U has eigenvalues exp(+2πi phase); positive phase is returned modulo one.
    """
    count = len(estimation_wires)
    for index, control in enumerate(estimation_wires):
        qml.Hadamard(control)
        power = np.linalg.matrix_power(unitary, 2 ** (count - 1 - index))
        qml.ctrl(qml.QubitUnitary, control=control)(power, wires=target_wires)
    qml.adjoint(qml.QFT)(wires=estimation_wires)


def phase_estimation(phase, precision=4):
    """Estimate U=diag(1, exp(2πi phase)) on |1>; array index y means y/2**m."""
    if not np.isfinite(phase):
        raise ValueError("phase must be finite")
    if not isinstance(precision, (int, np.integer)) or not 1 <= precision <= 9:
        raise ValueError("precision must be an integer from 1 to 9")
    unitary = np.diag([1, np.exp(2j * np.pi * phase)])
    @qml.qnode(qml.device("default.qubit", wires=precision + 1))
    def circuit():
        qml.PauliX(precision)
        qpe_operations(unitary, list(range(precision)), [precision])
        return qml.probs(wires=range(precision))
    return np.asarray(circuit())


def qpe_prediction(phase, precision):
    """Exact finite-QPE distribution, evaluated by a stable finite Fourier sum."""
    size = 2**precision
    delta = phase - np.arange(size) / size
    amplitude = np.exp(2j * np.pi * np.outer(delta, np.arange(size))).mean(axis=1)
    return np.abs(amplitude) ** 2
