# References and learning map

This is a collection of original teaching implementations of established methods, with no claim of a new code, algorithm, proof, or performance record. Course structure inspired the progression; source code and course answers were not copied. Links were checked during preparation on 28 October 2026. For precise implementation conventions and additional references, read the three topic notes in this folder.

| Track | Start with | Connection to this project |
|---|---|---|
| Circuits and algorithms | [PennyLane Codebook](https://pennylane.ai/codebook/) | Gates, entanglement, phase estimation and algorithm learning sequence |
| Phase estimation | [PennyLane QPE tutorial](https://pennylane.ai/qml/demos/tutorial_qpe) | Controlled powers, inverse QFT and finite phase precision |
| Error correction | [IBM Quantum Learning: CSS codes](https://quantum.cloud.ibm.com/learning/en/courses/foundations-of-quantum-error-correction/quantum-code-constructions/css-codes) | Commuting binary checks and independent X/Z error components |
| Shor error-correcting code | [PennyLane Codebook: Are You Shor This Works?](https://pennylane.ai/codebook/quantum-error-correction/are-you-shor-this-works) | Nine-qubit encoding and Pauli error correction |
| Dynamics | [QuTiP dynamics guide](https://qutip.readthedocs.io/en/stable/guide/dynamics/dynamics-intro.html) | Schrödinger and Lindblad solvers |
| Graduate background | [MIT Quantum Information Science, Chuang and Shor](https://scripts.mit.edu/~cua/8.371/S2008/index.php) | Broader algorithms, error correction, and information theory context |

## Primary literature

- P. W. Shor, *Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer*, [arXiv:quant-ph/9508027](https://arxiv.org/abs/quant-ph/9508027). The repository implements a small dense-unitary illustration of order finding, not the efficient arithmetic needed for large inputs.
- A. W. Harrow, A. Hassidim, S. Lloyd, *Quantum algorithm for solving linear systems of equations*, [arXiv:0811.3171](https://arxiv.org/abs/0811.3171). Our two-dimensional circuit exposes eigenvalue inversion and postselection; it does not realize an asymptotic speedup.
- R. Laflamme, C. Miquel, J. P. Paz, W. H. Zurek, *Perfect Quantum Error Correction Code*, [arXiv:quant-ph/9602019](https://arxiv.org/abs/quant-ph/9602019). Background for five-qubit protection of one logical qubit; equivalent stabilizer conventions can differ by Clifford transformations.
- J.-P. Tillich and G. Zémor, *Quantum LDPC codes with positive rate and minimum distance proportional to n¹ᐟ²*, [arXiv:0903.0566](https://arxiv.org/abs/0903.0566), published 2014. The implemented hypergraph-product construction accepts general binary seed matrices. The simple repetition-seed family used here has vanishing rate and should not be confused with the paper's positive-rate examples.

The remaining specialized references, including the surface-code and Suzuki constructions and JAX precision documentation, appear in [QEC notes](qec_notes.md), [algorithm notes](algorithms_notes.md), and [dynamics notes](dynamics_notes.md).
