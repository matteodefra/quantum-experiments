"""Toy Shor order-finding with a real modular permutation and sampled QPE outcomes.

Dense matrices and a small register cap make the implementation educational only.
No order or factor is hardcoded; this is not a scalable reversible arithmetic circuit.
"""
from fractions import Fraction
from math import gcd
import numpy as np
import pennylane as qml
from .phase import qpe_operations


def modular_multiplication(a, modulus):
    """U|x>=|a*x mod N> for x<N and U|x>=|x> otherwise; requires gcd(a,N)=1."""
    if not isinstance(modulus, (int, np.integer)) or not 3 <= modulus <= 31:
        raise ValueError("modulus must be an integer from 3 to 31 for this dense demo")
    if not isinstance(a, (int, np.integer)) or not 1 < a < modulus or gcd(int(a), int(modulus)) != 1:
        raise ValueError("a must satisfy 1<a<N and gcd(a,N)=1")
    size = 2 ** (int(modulus) - 1).bit_length()
    unitary = np.zeros((size, size))
    for x in range(size):
        unitary[(a * x) % modulus if x < modulus else x, x] = 1
    return unitary


def order_probabilities(a=2, modulus=15, precision=6):
    """Return exact QPE distribution for modular multiplication with target |1>."""
    unitary = modular_multiplication(a, modulus)
    n_target = (int(modulus) - 1).bit_length()
    if not isinstance(precision, (int, np.integer)) or precision < 1 or precision + n_target > 11:
        raise ValueError("choose positive precision with at most 11 total wires")
    targets = list(range(precision, precision + n_target))
    estimates = list(range(precision))
    @qml.qnode(qml.device("default.qubit", wires=precision + n_target))
    def circuit():
        qml.PauliX(targets[-1])  # |00...001>, not an assumed order eigenstate
        qpe_operations(unitary, estimates, targets)
        return qml.probs(wires=estimates)
    probs = np.maximum(np.asarray(circuit()), 0)
    return probs / probs.sum()


def recover_order(outcome, precision, a, modulus):
    """Try the bounded rational denominator; accept only a valid modular order.

    A sample s/r can reduce to a denominator smaller than r. We reject that
    sample and retry; no classical scan over all possible orders is performed.
    """
    if not 0 <= outcome < 2**precision:
        raise ValueError("outcome is outside the phase register")
    if outcome == 0:
        return None
    fraction = Fraction(int(outcome), 2**precision).limit_denominator(modulus)
    candidate = fraction.denominator
    if pow(int(a), candidate, int(modulus)) != 1:
        return None
    # Remove extraneous divisors if a noisy rational produced a multiple of r.
    order = candidate
    for divisor in range(2, candidate + 1):
        while order % divisor == 0 and pow(int(a), order // divisor, int(modulus)) == 1:
            order //= divisor
    return order


def shor_factor(modulus=15, a=2, precision=6, shots=32, seed=7):
    """Sample QPE then validate order and extract factors with gcd.

    Returns a transparent attempt log and None on unsuccessful sampling/base.
    Assumes a small odd composite input; it is a demonstration of the core
    order-finding reduction, not a complete primality/prime-power preprocessing API.
    """
    if not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValueError("shots must be a positive integer")
    probabilities = order_probabilities(a, modulus, precision)
    rng = np.random.default_rng(seed)
    outcomes = rng.choice(len(probabilities), size=shots, p=probabilities)
    attempts = []
    factors = None
    for y in outcomes:
        order = recover_order(int(y), precision, a, modulus)
        attempts.append({"outcome": int(y), "phase": float(y / 2**precision), "order": order})
        if order is None or order % 2:
            continue
        half_power = pow(int(a), order // 2, int(modulus))
        if half_power in (1, modulus - 1):
            continue
        factor = gcd(half_power - 1, int(modulus))
        if 1 < factor < modulus:
            factors = tuple(sorted((factor, modulus // factor)))
            break
    return {"modulus": modulus, "base": a, "factors": factors,
            "attempts": attempts, "probabilities": probabilities}
