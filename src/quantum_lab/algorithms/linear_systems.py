"""A fully explicit two-dimensional HHL circuit and honest postselection diagnostics."""
import numpy as np
import pennylane as qml
from scipy.linalg import expm
from .phase import qpe_operations
from .protocols import normalized_qubit


def hhl_solve(matrix=None, rhs=None, precision=3, scale=4.0):
    """Simulate HHL for a 2x2 positive-definite Hermitian matrix.

    Eigenphases are lambda/scale, so require 0 < lambda < scale. The controlled
    rotation uses C=scale/2**precision and lambda_y=scale*y/2**precision. The
    zero bin is rejected, not divided by zero. C decreases with precision here
    to keep every grid-bin rotation physical, reducing postselection success.

    `density_matrix` is the system conditioned ONLY on ancilla=1; finite QPE
    generally leaves it mixed. `clock_zero_solution` conditions additionally
    on a zero clock register and is a separate diagnostic, not a silently
    substituted HHL output. `direction_residual` optimally rescales this vector
    classically before comparing A*x and the normalized b.
    """
    matrix = np.asarray([[1.5, 0.5], [0.5, 1.5]] if matrix is None else matrix, dtype=complex)
    rhs = normalized_qubit([1, 0] if rhs is None else rhs)
    if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.conj().T):
        raise ValueError("matrix must be a finite 2x2 Hermitian matrix")
    eigenvalues = np.linalg.eigvalsh(matrix)
    if not np.isfinite(scale) or eigenvalues[0] <= 0 or eigenvalues[-1] >= scale:
        raise ValueError("require 0 < eigenvalues(matrix) < scale")
    if not isinstance(precision, (int, np.integer)) or not 1 <= precision <= 7:
        raise ValueError("precision must be an integer from 1 to 7")
    estimates, system, ancilla = list(range(precision)), precision, precision + 1
    unitary = expm(2j * np.pi * matrix / scale)
    size = 2**precision
    @qml.qnode(qml.device("default.qubit", wires=precision + 2))
    def circuit():
        qml.StatePrep(rhs, wires=system)
        qpe_operations(unitary, estimates, [system])
        for y in range(1, size):
            bits = [int(bit) for bit in f"{y:0{precision}b}"]
            qml.ctrl(qml.RY, control=estimates, control_values=bits)(
                2 * np.arcsin(1.0 / y), wires=ancilla)
        qml.adjoint(qpe_operations)(unitary, estimates, [system])
        return qml.state()
    state = np.asarray(circuit()).reshape(size, 2, 2)
    successful = state[:, :, 1]
    success = float(np.sum(np.abs(successful) ** 2))
    if success <= 1e-15:
        raise ValueError("postselection probability is numerically zero; increase phase precision")
    rho = successful.T @ successful.conj() / success
    exact = np.linalg.solve(matrix, rhs)
    exact /= np.linalg.norm(exact)
    clock_zero_success = float(np.sum(np.abs(successful[0]) ** 2))
    vector = successful[0] / np.sqrt(clock_zero_success) if clock_zero_success > 1e-15 else None
    residual = None
    if vector is not None:
        image = matrix @ vector
        best_scale = np.vdot(image, rhs) / np.vdot(image, image)
        residual = float(np.linalg.norm(best_scale * image - rhs))
    return {"density_matrix": rho, "success_probability": success,
            "fidelity": float(np.vdot(exact, rho @ exact).real),
            "purity": float(np.trace(rho @ rho).real),
            "classical_solution_state": exact,
            "clock_zero_solution": vector, "clock_zero_success": clock_zero_success,
            "direction_residual": residual, "eigenvalues": eigenvalues,
            "rotation_scale": scale / size, "qnode": circuit}
