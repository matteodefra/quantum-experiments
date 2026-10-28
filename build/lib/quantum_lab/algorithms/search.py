"""Single-target Grover search; dense phase oracle deliberately exposes the toy model."""
import numpy as np
import pennylane as qml


def grover_probabilities(n_qubits=3, marked=5, iterations=2):
    """Return exact measurement probabilities after a chosen number of iterations.

    Oracle construction knows the answer and is exponential in n: this is an
    amplitude-amplification experiment, not a speedup benchmark or real search API.
    """
    if not isinstance(n_qubits, (int, np.integer)) or not 1 <= n_qubits <= 8:
        raise ValueError("n_qubits must be an integer from 1 to 8")
    if not isinstance(marked, (int, np.integer)) or not 0 <= marked < 2**n_qubits:
        raise ValueError("marked must index a computational basis state")
    if not isinstance(iterations, (int, np.integer)) or not 0 <= iterations <= 100:
        raise ValueError("iterations must be an integer from 0 to 100")
    wires = list(range(n_qubits))
    signs = np.ones(2**n_qubits)
    signs[marked] = -1
    @qml.qnode(qml.device("default.qubit", wires=n_qubits))
    def circuit():
        for wire in wires:
            qml.Hadamard(wire)
        for _ in range(iterations):
            qml.DiagonalQubitUnitary(signs, wires=wires)
            qml.GroverOperator(wires=wires)
        return qml.probs(wires=wires)
    return np.asarray(circuit())


def grover_prediction(n_qubits, iterations):
    """Ideal single-target success: sin²((2r+1) asin(1/sqrt(N)))."""
    theta = np.arcsin(2.0 ** (-n_qubits / 2))
    return np.sin((2 * np.asarray(iterations) + 1) * theta) ** 2
