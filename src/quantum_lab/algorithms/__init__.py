"""Protocols, amplitude amplification, phase estimation, factoring and linear systems."""
from .protocols import (bell_circuit, gate_states, noisy_teleport, normalized_qubit, superdense,
                        teleport, teleportation_branches, teleportation_circuit)
from .search import grover_prediction, grover_probabilities
from .phase import phase_estimation, qpe_prediction
from .shor import modular_multiplication, order_probabilities, recover_order, shor_factor
from .linear_systems import hhl_solve

__all__ = ["bell_circuit", "gate_states", "noisy_teleport", "normalized_qubit", "superdense", "teleport",
           "teleportation_branches", "teleportation_circuit", "grover_prediction",
           "grover_probabilities", "phase_estimation", "qpe_prediction",
           "modular_multiplication", "order_probabilities", "recover_order", "shor_factor",
           "hhl_solve"]
