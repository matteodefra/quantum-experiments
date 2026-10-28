"""Small transparent GF(2) routines; dense binary storage, not a large-code engine."""
from itertools import combinations
import numpy as np


def bits(value, ndim=None):
    """Validate before converting: fractional/nonbinary inputs must not be truncated."""
    a = np.asarray(value)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"Expected {ndim} dimensions, got {a.ndim}")
    if not np.all((a == 0) | (a == 1)):
        raise ValueError("Entries must be binary (0 or 1)")
    return a.astype(np.uint8, copy=True)


def rref(matrix):
    a = bits(matrix, 2)
    pivots, row = [], 0
    for col in range(a.shape[1]):
        candidates = np.flatnonzero(a[row:, col])
        if not len(candidates):
            continue
        pivot = row + candidates[0]
        a[[row, pivot]] = a[[pivot, row]]
        for j in range(a.shape[0]):
            if j != row and a[j, col]:
                a[j] ^= a[row]
        pivots.append(col)
        row += 1
        if row == a.shape[0]:
            break
    return a, pivots


def rank(matrix):
    return len(rref(matrix)[1])


class RowSpace:
    """Reusable row-space membership, avoiding an elimination per Monte Carlo shot."""
    def __init__(self, matrix):
        reduced, self.pivots = rref(matrix)
        self.basis = reduced[:len(self.pivots)]
        self.n = reduced.shape[1]

    def contains(self, vector):
        v = bits(vector, 1)
        if len(v) != self.n:
            raise ValueError("Vector and row space have different widths")
        for row, pivot in zip(self.basis, self.pivots):
            if v[pivot]:
                v ^= row
        return not np.any(v)


def binary_errors(n, max_weight):
    """Enumerate by increasing Hamming weight (lexicographic ties)."""
    for weight in range(max_weight + 1):
        for support in combinations(range(n), weight):
            error = np.zeros(n, dtype=np.uint8)
            error[list(support)] = 1
            yield error


def syndrome_table(checks, max_weight=None):
    """Minimum-weight binary representatives up to a cap; exponential and tiny-code only.

    Complete enumeration defaults to n <= 20. The first encountered representative
    wins a tie. This minimizes error weight, not the probability of a logical coset.
    """
    h = bits(checks, 2)
    n = h.shape[1]
    if max_weight is None:
        if n > 20:
            raise ValueError("Full lookup is limited to n <= 20; supply max_weight")
        max_weight = n
    if not isinstance(max_weight, (int, np.integer)) or not 0 <= max_weight <= n:
        raise ValueError("max_weight must be an integer between 0 and n")
    table, target_size = {}, 2 ** rank(h)
    for error in binary_errors(n, max_weight):
        key = tuple((h @ error % 2).tolist())
        table.setdefault(key, error)
        if len(table) == target_size:
            break
    return table
