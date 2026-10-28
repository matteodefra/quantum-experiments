"""General CSS checks, a planar surface patch, and hypergraph-product qLDPC codes."""
from dataclasses import dataclass
import numpy as np
from .binary import bits, rank, RowSpace, syndrome_table, binary_errors


@dataclass
class CSSCode:
    hx: np.ndarray
    hz: np.ndarray
    name: str = "CSS code"

    def __post_init__(self):
        self.hx, self.hz = bits(self.hx, 2), bits(self.hz, 2)
        if self.hx.shape[1] != self.hz.shape[1] or self.hx.shape[1] == 0:
            raise ValueError("X and Z checks need the same positive number of columns")
        if np.any(self.hx @ self.hz.T % 2):
            raise ValueError("CSS checks must satisfy Hx @ Hz.T = 0 mod 2")
        self.n = self.hx.shape[1]
        self.k = self.n - rank(self.hx) - rank(self.hz)
        self.x_space, self.z_space = RowSpace(self.hx), RowSpace(self.hz)

    def _vector(self, value):
        a = bits(value, 1)
        if len(a) != self.n:
            raise ValueError("Pauli component must have n entries")
        return a

    def syndrome(self, x, z):
        """Return (Z-check outcomes detecting X, X-check outcomes detecting Z)."""
        x, z = self._vector(x), self._vector(z)
        return self.hz @ x % 2, self.hx @ z % 2

    def is_stabilizer(self, x, z):
        return self.x_space.contains(self._vector(x)) and self.z_space.contains(self._vector(z))

    def residual_status(self, x, z):
        sx, sz = self.syndrome(x, z)
        if np.any(sx) or np.any(sz):
            return "detectable"
        return "stabilizer" if self.is_stabilizer(x, z) else "logical"

    def distance_up_to(self, limit=3):
        """Exact CSS distance if <= limit; otherwise None means only a lower bound.

        It suffices to examine pure X and pure Z operators for CSS minimum distance.
        Enumeration scales combinatorially and is deliberately bounded by the caller.
        """
        if not isinstance(limit, (int, np.integer)) or not 1 <= limit <= self.n:
            raise ValueError("limit must be an integer between 1 and n")
        for error in binary_errors(self.n, limit):
            weight = int(error.sum())
            if weight == 0:
                continue
            if (not np.any(self.hz @ error % 2) and not self.x_space.contains(error)) or (
                not np.any(self.hx @ error % 2) and not self.z_space.contains(error)):
                return weight
        return None


class CSSLookupDecoder:
    """Separate minimum-Hamming-weight X/Z decoding; an educational tiny-code baseline.

    This is not maximum-likelihood logical decoding. If max_weight truncates a
    table, an unseen syndrome is declared a failure rather than silently corrected.
    """
    def __init__(self, code, max_weight=None):
        self.code = code
        self.x_table = syndrome_table(code.hz, max_weight)
        self.z_table = syndrome_table(code.hx, max_weight)

    def decode(self, syndrome_x, syndrome_z):
        sx, sz = bits(syndrome_x, 1), bits(syndrome_z, 1)
        if len(sx) != self.code.hz.shape[0] or len(sz) != self.code.hx.shape[0]:
            raise ValueError("Wrong syndrome lengths")
        x = self.x_table.get(tuple(sx.tolist()))
        z = self.z_table.get(tuple(sz.tolist()))
        return None if x is None or z is None else (x.copy(), z.copy())


def steane_code():
    h = np.array([[1, 1, 1, 1, 0, 0, 0],
                  [1, 1, 0, 0, 1, 1, 0],
                  [1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
    return CSSCode(h, h, "Steane [[7,1,3]]")


def rotated_surface_code():
    """Planar rotated [[9,1,3]] patch, row-major 3x3 data-qubit numbering.

    There is no periodic wrapping. Weight-2 checks terminate its four boundaries.
    X logical: left column (0,3,6). Z logical: top row (0,1,2).
    """
    hx, hz = np.zeros((4, 9), np.uint8), np.zeros((4, 9), np.uint8)
    for row, support in zip(hx, [(0, 1), (1, 2, 4, 5), (3, 4, 6, 7), (7, 8)]):
        row[list(support)] = 1
    for row, support in zip(hz, [(0, 1, 3, 4), (2, 5), (3, 6), (4, 5, 7, 8)]):
        row[list(support)] = 1
    return CSSCode(hx, hz, "Rotated planar surface [[9,1,3]]")


def repetition_checks(length):
    """Open-chain [length,1,length] classical repetition parity checks."""
    if not isinstance(length, (int, np.integer)) or length < 2:
        raise ValueError("length must be an integer >= 2")
    h = np.zeros((length - 1, length), np.uint8)
    for i in range(length - 1):
        h[i, i:i + 2] = 1
    return h


def hypergraph_product(h1, h2, name="Hypergraph-product CSS"):
    """Tillich-Zemor construction, dense binary representation for modest examples.

    Hx = [H1 tensor I_n2 | I_m1 tensor H2.T]
    Hz = [I_n1 tensor H2 | H1.T tensor I_m2]
    n = n1*n2 + m1*m2. Sparse inputs give bounded-weight checks when their
    row AND column weights stay bounded as the classical family grows.
    """
    h1, h2 = bits(h1, 2), bits(h2, 2)
    m1, n1 = h1.shape
    m2, n2 = h2.shape
    hx = np.hstack([np.kron(h1, np.eye(n2, dtype=np.uint8)),
                    np.kron(np.eye(m1, dtype=np.uint8), h2.T)])
    hz = np.hstack([np.kron(np.eye(n1, dtype=np.uint8), h2),
                    np.kron(h1.T, np.eye(m2, dtype=np.uint8))])
    return CSSCode(hx, hz, name)


def wilson_interval(successes, trials, z=1.96):
    """Approximate 95% binomial confidence interval (Wilson score)."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Require 0 <= count <= trials and trials > 0")
    p, z2 = successes / trials, z * z
    center = (p + z2 / (2 * trials)) / (1 + z2 / trials)
    radius = z * np.sqrt(p * (1-p) / trials + z2 / (4 * trials**2)) / (1 + z2 / trials)
    return max(0., center - radius), min(1., center + radius)


def simulate_code_capacity(code, probabilities, shots=2000, seed=42, max_weight=None):
    """One perfect syndrome round after independent depolarizing data noise.

    Per qubit: I with 1-p, X/Y/Z each p/3. Failure = nonstabilizer residual
    OR decoder refusal. No gate, ancilla, measurement, or repeated-round noise.
    """
    if not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    probabilities = np.asarray(probabilities, float)
    if probabilities.ndim != 1 or not np.all(np.isfinite(probabilities)) or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("probabilities must be a finite vector in [0,1]")
    decoder = CSSLookupDecoder(code, max_weight)
    rng, rows = np.random.default_rng(seed), []
    for p in probabilities:
        failures, refusals = 0, 0
        for _ in range(shots):
            # Draw locations independently, then draw a nonidentity Pauli uniformly.
            locations = rng.random(code.n) < p
            paulis = rng.integers(1, 4, code.n)  # 1=X, 2=Y, 3=Z
            x = (locations & (paulis != 3)).astype(np.uint8)
            z = (locations & (paulis != 1)).astype(np.uint8)
            correction = decoder.decode(*code.syndrome(x, z))
            if correction is None:
                failures += 1
                refusals += 1
            elif not code.is_stabilizer(x ^ correction[0], z ^ correction[1]):
                failures += 1
        low, high = wilson_interval(failures, shots)
        rows.append(dict(p=float(p), failure_rate=failures/shots, low=low, high=high,
                         failures=failures, decoder_refusals=refusals, shots=shots))
    return rows


def plot_surface_patch(ax=None):
    """Visualize the actual X/Z support matrices, including open boundary checks."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    code = rotated_surface_code()
    xy = np.array([(i % 3, -(i // 3)) for i in range(9)], float)
    for checks, color, label in [(code.hx, "#2563eb", "X"), (code.hz, "#f97316", "Z")]:
        for i, row in enumerate(checks):
            points = xy[np.flatnonzero(row)]
            if len(points) == 4:
                center = points.mean(axis=0)
                angles = np.arctan2(points[:, 1]-center[1], points[:, 0]-center[0])
                ax.add_patch(Polygon(points[np.argsort(angles)], facecolor=color, alpha=.22))
            else:
                center = points.mean(axis=0)
                center += (center - np.array([1, -1])) * .3
                ax.plot(*points.T, color=color, linewidth=7, alpha=.35)
            ax.text(*center, f"{label}{i}", color=color, ha="center", va="center", weight="bold")
    ax.scatter(*xy.T, s=220, c="#0f172a", zorder=5)
    for i, point in enumerate(xy):
        ax.text(*point, str(i), color="white", ha="center", va="center", zorder=6)
    ax.set(xlim=(-.6, 2.6), ylim=(-2.6, .6), aspect="equal",
           title="Rotated planar surface code: 9 data qubits, 8 checks")
    ax.axis("off")
    return ax
