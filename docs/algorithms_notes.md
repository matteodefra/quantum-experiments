# Circuit and algorithm design notes

The circuit modules implement standard algorithms in original code. They are educational simulations, not proposed new algorithms or performance benchmarks against classical computing. Course references motivated the progression; code is not copied from course solutions.

## Run the experiments

From the project root, after the editable installation:

```bash
python scripts/algorithms/protocols.py
python scripts/algorithms/algorithms.py --seed 7
pytest tests/test_algorithms.py
```

The scripts write figures, a CSV, and a JSON summary into `results/algorithms/`. Both accept `--output PATH`. Start with `notebooks/01_gates_protocols.ipynb`, then `notebooks/02_quantum_algorithms.ipynb`.

## Public interfaces

| Function | Purpose | Important convention |
|---|---|---|
| `gate_states()` | Examples of H, X, Y, Z, S and T action | Complex amplitudes, not probabilities |
| `bell_circuit()` | Return a drawable PennyLane Bell-state QNode | Wire 0 is most significant |
| `teleport(state)` | Bob's final density matrix | Deferred-measurement circuit |
| `teleportation_branches(state)` | All four explicit classical measurement/correction branches | Keys `(m0,m1)`; apply X then Z |
| `noisy_teleport(state, probability)` | Depolarize one Bell-resource half and teleport | PennyLane p=3/4 means full mixing |
| `superdense((a,b))` | Decode two classical bits | Output index is `2*a+b` |
| `grover_probabilities(n_qubits, marked, iterations)` | Single-target amplitude amplification | Target supplied to an exponentially represented oracle |
| `phase_estimation(phase, precision)` | QPE on a known eigenstate | Output index y means y/2**precision |
| `modular_multiplication(a, modulus)` | Full reversible modular multiplication | Fix unused basis states; require coprimality |
| `order_probabilities(a, modulus, precision)` | QPE with target input integer 1 | The target is a superposition of order eigenstates |
| `shor_factor(...)` | Sample QPE and recover factors | Reject unvalidated orders; failure returns None |
| `hhl_solve(matrix, rhs, precision, scale)` | Explicit 2×2 positive-definite HHL circuit | Distinguish ancilla postselection from joint clock/ancilla postselection |

## Decisions and limitations

- **Bit ordering:** state tensors, probability arrays and QPE all use PennyLane's first-wire-most-significant ordering. Tests include exact phase 3/8 and every superdense message, so an accidental bit reversal cannot quietly pass.
- **Teleportation:** coherent CNOT/CZ corrections are a simulation of deferred measurement. They do not replace the two classical bits required by distant parties. Explicit branch calculations verify every possible measurement outcome, including complex input amplitudes.
- **Noise parameter:** `DepolarizingChannel(p)` means identity with probability 1−p and each of X/Y/Z with probability p/3. The pure-input fidelity is 1−2p/3; full mixing occurs at p=3/4.
- **Grover:** oracle construction already receives the marked state. This demonstrates the amplitude-amplification mechanism. The supplied oracle representation is not efficient database access. Register size is capped at eight qubits.
- **QPE:** exact probabilities are available because this is a simulator. Generic finite-shot estimates require an additional estimator. Phases are circular and defined modulo one.
- **Shor:** modular multiplication is a genuine permutation for every supported input and fixes unused states to preserve unitarity. Dense matrices replace scalable modular arithmetic. A reduced measured fraction can conceal the full order; this implementation rejects such outcomes and retries, rather than performing a classical search for the missing order. The default N=15 case uses ten total wires. Inputs are capped at N≤31 and at most eleven wires. The six-bit default phase precision is not a general factoring guarantee. Prime testing and prime-power preprocessing are out of scope.
- **HHL:** the matrix must be 2×2, Hermitian, positive definite, with eigenvalues strictly below `scale`. Dense exponentiation and classical eigensolvers are used to build and validate the toy model. The ancilla rotation uses the smallest positive grid eigenvalue as C, avoiding invalid rotations on any represented bin. This choice decreases postselection probability as phase resolution grows.
- **Finite-precision HHL:** ancilla-only postselection generally leaves a mixed system state because the clock remains entangled. `density_matrix`, `fidelity`, `purity` and `success_probability` describe this output. `clock_zero_solution` and `clock_zero_success` describe additional clock-zero postselection and must not be presented as the ancilla-only output. `direction_residual` classically rescales that vector before checking A x≈b; a normalized state alone does not contain the solution norm.
- **What is not demonstrated:** scalable state preparation, fault tolerance, hardware communication, an asymptotic speedup benchmark, or a new theorem.

## Adversarial checks

The algorithm test module checks random complex teleportation inputs and every branch, every superdense message, all eight Grover targets over several iteration counts, off-grid/negative/modulo-one QPE against an independently evaluated finite Fourier sum, modular permutation action and unitarity, sampled factoring with both successful and failing bases, zero-outcome failure without a classical fallback, HHL probability against C²‖A⁻¹b‖², complex right-hand sides, mixed off-grid outputs, and invalid inputs.

Validated locally with PennyLane 0.45.1: **22 tests passed**. Default examples recovered factors (3,5); HHL fidelity was 0.9999999999999998, ancilla success was 0.15625000000000022, and the solution-direction residual was approximately 3.8×10⁻¹⁶. These are numerical checks on these instances, not proofs of correctness at arbitrary scale.

## References

- [PennyLane Codebook](https://pennylane.ai/codebook/) — learning progression.
- [IBM Quantum Learning: teleportation](https://quantum.cloud.ibm.com/learning/en/modules/computer-science/quantum-teleportation) — protocol resources and corrections.
- [IBM Quantum Learning: superdense coding](https://quantum.cloud.ibm.com/learning/en/courses/basics-of-quantum-information/entanglement-in-action/superdense-coding) — protocol and conventions.
- [PennyLane amplitude amplification demo](https://pennylane.ai/demos/tutorial_intro_amplitude_amplification) — oracle/reflection interpretation.
- [PennyLane QPE documentation](https://docs.pennylane.ai/en/stable/code/api/pennylane.QuantumPhaseEstimation.html) — eigenphase convention.
- [IBM Quantum Shor tutorial](https://quantum.cloud.ibm.com/docs/en/tutorials/shors-algorithm) — actual modular-multiplication order finding.
- [IBM Quantum Shor course](https://quantum.cloud.ibm.com/learning/en/modules/computer-science/shors-algorithm) — factoring reduction.
- [Harrow, Hassidim and Lloyd, 2009, arXiv:0811.3171](https://arxiv.org/abs/0811.3171) — original linear-systems algorithm and assumptions.
- [PennyLane HHL demo](https://pennylane.ai/demos/linear_equations_hhl_qrisp_catalyst) — further implementation study.

Links checked while preparing this project on 2026-10-28. External APIs and course pages may evolve; use the project's tested dependency versions for reproducibility.
