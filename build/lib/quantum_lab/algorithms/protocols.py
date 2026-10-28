"""Small PennyLane circuits with an explicit, most-significant-wire-first convention."""
from __future__ import annotations
import numpy as np
import pennylane as qml


def normalized_qubit(state):
    """Validate and normalize a nonzero two-component complex vector."""
    state = np.asarray(state, dtype=complex)
    if state.shape != (2,) or not np.all(np.isfinite(state)) or np.linalg.norm(state) == 0:
        raise ValueError("state must be a finite nonzero two-component vector")
    return state / np.linalg.norm(state)


def gate_states():
    """Return H|0>, X|0>, Y|0>, Z|+>, S|+>, and T|+>."""
    zero, plus = np.array([1, 0]), np.ones(2) / np.sqrt(2)
    return {name: np.asarray(qml.matrix(gate(0))) @ initial for name, gate, initial in [
        ("H|0>", qml.Hadamard, zero), ("X|0>", qml.PauliX, zero),
        ("Y|0>", qml.PauliY, zero), ("Z|+>", qml.PauliZ, plus),
        ("S|+>", qml.S, plus), ("T|+>", qml.T, plus)]}


def bell_circuit():
    """Return a two-wire QNode preparing (|00> + |11>)/sqrt(2)."""
    @qml.qnode(qml.device("default.qubit", wires=2))
    def circuit():
        qml.Hadamard(0)
        qml.CNOT(wires=[0, 1])
        return qml.state()
    return circuit


def teleportation_circuit():
    """Return Bob's state using coherent controls (deferred measurement).

    Wire 0 is the input; wires 1 and 2 are the shared Bell pair. The final
    CNOT/CZ implement the same corrections as two classical measurement bits.
    They are not a physical communication-free teleportation implementation.
    """
    @qml.qnode(qml.device("default.qubit", wires=3))
    def circuit(state):
        qml.StatePrep(state, wires=0)
        qml.Hadamard(1)
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[0, 1])
        qml.Hadamard(0)
        qml.CNOT(wires=[1, 2])
        qml.CZ(wires=[0, 2])
        return qml.density_matrix(wires=[2])
    return circuit


def teleport(state):
    """Return the final one-qubit density matrix held by Bob."""
    return np.asarray(teleportation_circuit()(normalized_qubit(state)))


def teleportation_branches(state):
    """Explicitly condition on Alice's two classical bits and correct Bob.

    A simulator computes all four branches. A single experimental run observes
    only one branch and sends its two bits. Keys are (m0, m1), in wire order.
    """
    state = normalized_qubit(state)
    @qml.qnode(qml.device("default.qubit", wires=3))
    def before_measurement():
        qml.StatePrep(state, wires=0)
        qml.Hadamard(1)
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[0, 1])
        qml.Hadamard(0)
        return qml.state()
    amplitudes = np.asarray(before_measurement()).reshape(4, 2)
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    branches = {}
    for index, raw in enumerate(amplitudes):
        m0, m1 = divmod(index, 2)
        probability = float(np.vdot(raw, raw).real)
        corrected = np.linalg.matrix_power(z, m0) @ np.linalg.matrix_power(x, m1) @ raw
        branches[(m0, m1)] = {"probability": probability, "state": corrected / np.sqrt(probability)}
    return branches


def superdense(message):
    """Transmit (phase_bit, flip_bit); probabilities index 2*phase_bit+flip_bit."""
    if len(message) != 2 or any(bit not in (0, 1) for bit in message):
        raise ValueError("message must contain two bits")
    phase, flip = message
    @qml.qnode(qml.device("default.qubit", wires=2))
    def circuit():
        qml.Hadamard(0)
        qml.CNOT(wires=[0, 1])
        if flip:
            qml.PauliX(0)
        if phase:
            qml.PauliZ(0)
        qml.CNOT(wires=[0, 1])
        qml.Hadamard(0)
        return qml.probs(wires=[0, 1])
    return np.asarray(circuit())


def noisy_teleport(state, probability):
    """Teleport through a Bell pair with one depolarized half.

    PennyLane's channel is (1-p)rho + p/3 (XrhoX+YrhoY+ZrhoZ).
    p=3/4, not p=1, gives a completely mixed single-qubit output.
    """
    state = normalized_qubit(state)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability must lie in [0, 1]")
    @qml.qnode(qml.device("default.mixed", wires=3))
    def circuit():
        qml.StatePrep(state, wires=0)
        qml.Hadamard(1)
        qml.CNOT(wires=[1, 2])
        qml.DepolarizingChannel(probability, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.Hadamard(0)
        qml.CNOT(wires=[1, 2])
        qml.CZ(wires=[0, 2])
        return qml.density_matrix(wires=[2])
    return np.asarray(circuit())
