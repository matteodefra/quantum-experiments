"""Ideal stabilizer recovery for the Shor and five-qubit codes.

Pauli strings run left to right in wire order 0,...,n-1 (wire 0 is the
most significant bit). Binary Paulis ignore their physically irrelevant phase.
"""
from dataclasses import dataclass
import numpy as np
from .binary import RowSpace, rank


def pauli_bits(pauli):
    if not pauli or any(p not in "IXYZ" for p in pauli):
        raise ValueError("Use a nonempty string of I, X, Y, Z")
    return np.array([p in "XY" for p in pauli] + [p in "ZY" for p in pauli], dtype=np.uint8)


def apply_pauli(state, pauli):
    """Apply a tensor Pauli in O(2**n) memory, without constructing a matrix."""
    pauli_bits(pauli)
    state = np.asarray(state, dtype=complex)
    n = len(pauli)
    if state.shape != (2 ** n,):
        raise ValueError("State dimension does not match the Pauli string")
    index = np.arange(2 ** n)
    destination, phase = index.copy(), np.ones(len(index), complex)
    for wire, p in enumerate(pauli):
        bit = (index >> (n - 1 - wire)) & 1
        if p in "XY":
            destination ^= 1 << (n - 1 - wire)
        if p in "ZY":
            phase *= 1 - 2 * bit
        if p == "Y":
            phase *= 1j
    result = np.empty_like(state)
    result[destination] = phase * state
    return result


def single_pauli_errors(n):
    for wire in range(n):
        for p in "XYZ":
            yield "I" * wire + p + "I" * (n - wire - 1)


@dataclass
class StabilizerCode:
    name: str
    generators: tuple[str, ...]
    logical_x: str
    logical_z: str

    def __post_init__(self):
        self.n = len(self.logical_x)
        strings = (*self.generators, self.logical_x, self.logical_z)
        if any(len(p) != self.n for p in strings):
            raise ValueError("All Pauli strings must have the same length")
        self.checks = np.array([pauli_bits(p) for p in self.generators])
        self.space = RowSpace(self.checks)
        if len(self.generators) != self.n - 1 or rank(self.checks) != self.n - 1:
            raise ValueError("This educational state encoder requires independent [[n,1]] checks")
        if np.any(self.checks[:, :self.n] @ self.checks[:, self.n:].T % 2 ^
                  self.checks[:, self.n:] @ self.checks[:, :self.n].T % 2):
            raise ValueError("Stabilizers do not commute")
        if any(any(self.syndrome(p)) for p in (self.logical_x, self.logical_z)):
            raise ValueError("Logical operators must commute with the stabilizers")
        x, z = pauli_bits(self.logical_x), pauli_bits(self.logical_z)
        if (x[:self.n] @ z[self.n:] + x[self.n:] @ z[:self.n]) % 2 != 1:
            raise ValueError("Logical X and Z must anticommute")
        self.decoder = {self.syndrome("I" * self.n): "I" * self.n}
        for error in single_pauli_errors(self.n):
            key = self.syndrome(error)
            previous = self.decoder.setdefault(key, error)
            if not self.space.contains(pauli_bits(previous) ^ pauli_bits(error)):
                raise ValueError("This code cannot correct every single-qubit Pauli error")

    def syndrome(self, error):
        e = pauli_bits(error)
        if len(e) != 2 * self.n:
            raise ValueError("Error has the wrong number of qubits")
        return tuple(((self.checks[:, :self.n] @ e[self.n:] +
                       self.checks[:, self.n:] @ e[:self.n]) % 2).tolist())

    def logical_basis(self):
        """Project to all +1 stabilizers and +1 logical Z; only tiny statevectors.

        This is a reference mathematical encoder, not a fault-tolerant circuit.
        """
        if self.n > 12:
            raise ValueError("Dense statevector reference encoder is limited to n <= 12")
        for seed in range(2 ** self.n):
            zero = np.zeros(2 ** self.n, complex)
            zero[seed] = 1
            for p in (*self.generators, self.logical_z):
                zero = (zero + apply_pauli(zero, p)) / 2
            norm = np.linalg.norm(zero)
            if norm > 1e-12:
                zero /= norm
                return zero, apply_pauli(zero, self.logical_x)
        raise ValueError("The chosen +1 eigenspace is empty")

    def encode(self, amplitudes):
        amplitudes = np.asarray(amplitudes, complex)
        if amplitudes.shape != (2,) or not np.isclose(np.linalg.norm(amplitudes), 1):
            raise ValueError("Supply two normalized complex amplitudes")
        zero, one = self.logical_basis()
        return amplitudes[0] * zero + amplitudes[1] * one

    def measure_syndrome(self, state):
        """Read an already definite syndrome; reject coherent mixtures of syndromes.

        Pauli-corrupted code states have definite syndromes. General noise requires
        stochastic projective syndrome measurement, which this helper does not model.
        """
        state = np.asarray(state, complex)
        if not np.isclose(np.linalg.norm(state), 1):
            raise ValueError("State must be normalized")
        expectations = [np.vdot(state, apply_pauli(state, p)).real for p in self.generators]
        if not np.allclose(np.abs(expectations), 1, atol=1e-8):
            raise ValueError("State is a superposition of syndrome sectors")
        return tuple(int(value < 0) for value in expectations)

    def sample_syndrome(self, state, rng=None):
        """Sequential commuting projective measurements, returning state and bits.

        This statevector reference supports coherent superpositions of syndromes.
        Measurement is ideal; no physical ancilla circuit or measurement faults.
        """
        rng = np.random.default_rng() if rng is None else rng
        state = np.asarray(state, complex).copy()
        if state.shape != (2 ** self.n,) or not np.isclose(np.linalg.norm(state), 1):
            raise ValueError("Supply a normalized n-qubit statevector")
        outcomes = []
        for generator in self.generators:
            transformed = apply_pauli(state, generator)
            probability_plus = np.clip((1 + np.vdot(state, transformed).real) / 2, 0, 1)
            outcome = int(rng.random() >= probability_plus)
            state = state + (-1 if outcome else 1) * transformed
            state /= np.linalg.norm(state)
            outcomes.append(outcome)
        return state, tuple(outcomes)

    def recover_projective(self, state, rng=None):
        collapsed, syndrome = self.sample_syndrome(state, rng)
        if syndrome not in self.decoder:
            raise ValueError("Syndrome is outside the single-Pauli decoder table")
        return apply_pauli(collapsed, self.decoder[syndrome]), syndrome

    def recover(self, state):
        syndrome = self.measure_syndrome(state)
        if syndrome not in self.decoder:
            raise ValueError("Syndrome is outside the single-Pauli decoder table")
        return apply_pauli(state, self.decoder[syndrome])


def shor_code():
    return StabilizerCode("Shor [[9,1,3]]", (
        "ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII", "IIIIIIZZI", "IIIIIIIZZ",
        "XXXXXXIII", "IIIXXXXXX"), "ZIIZIIZII", "XXXIIIIII")


def five_qubit_code():
    return StabilizerCode("Five-qubit [[5,1,3]]", (
        "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"), "XXXXX", "ZZZZZ")


def shor_encoding_gates():
    """Queue PennyLane gates; input is on wire 0, all other wires begin in |0>."""
    import pennylane as qml
    qml.CNOT(wires=[0, 3])
    qml.CNOT(wires=[0, 6])
    for wire in (0, 3, 6):
        qml.Hadamard(wires=wire)
        qml.CNOT(wires=[wire, wire + 1])
        qml.CNOT(wires=[wire, wire + 2])


def shor_circuit_state(amplitudes):
    import pennylane as qml
    amplitudes = np.asarray(amplitudes, complex)
    if amplitudes.shape != (2,) or not np.isclose(np.linalg.norm(amplitudes), 1):
        raise ValueError("Supply two normalized complex amplitudes")
    device = qml.device("default.qubit", wires=9)
    @qml.qnode(device)
    def circuit():
        qml.StatePrep(amplitudes, wires=0)
        shor_encoding_gates()
        return qml.state()
    return np.asarray(circuit())
