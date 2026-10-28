# Error correction: conventions, limits, and references

These modules implement known constructions and original educational experiments. They are not a claim of a novel code, theorem, decoder, threshold, or quantum advantage.

## Conventions

- Pauli strings use wire 0 on the left; statevectors use that wire as the most significant bit.
- Binary Paulis use `(x | z)`, ignoring global phase. A Y has both bits set.
- CSS `syndrome(x,z)` returns `(Hz @ x % 2, Hx @ z % 2)`: first the syndrome detecting X components, then the syndrome detecting Z components.
- CSS rows need not be independent. `k = n - rank_GF2(Hx) - rank_GF2(Hz)` uses binary rank.
- Successful recovery means the residual belongs to the stabilizer row space. A residual with zero syndrome can still be a logical Pauli.

## Scope

`StabilizerCode` is a one-logical-qubit reference statevector implementation. Its projection encoder is capped at 12 physical qubits. Shor additionally includes an explicit PennyLane gate encoder. `measure_syndrome` accepts states with a definite syndrome; `sample_syndrome` and `recover_projective` perform ideal stochastic projective measurements on coherent errors. None of these are faulty-ancilla measurement circuits.

The rotated surface patch is **planar**, with nine data qubits and eight independent checks. The two-body checks are open boundaries. Logical X crosses the left column; logical Z crosses the top row. The tests independently establish distance three by enumerating low-weight logical candidates.

The generic hypergraph-product function accepts arbitrary binary classical checks. Its dense binary storage is suitable for modest examples, not production-scale qLDPC simulation. Repetition-seed products form a bounded-weight, vanishing-rate family. The 58-qubit Hamming-seed product has 16 logical qubits; one finite example does not establish an asymptotic rate-distance result.

The component lookup decoder minimizes binary Hamming weight separately for X and Z, breaking ties lexicographically. It is not a maximum-likelihood logical-coset decoder. A bounded table reports unseen syndromes as refusals. Monte Carlo includes refusals in the total failure rate and records them separately. For the 58-qubit example, failure refers to aggregate logical failure across its 16 logical qubits, not failure per logical qubit.

Noise is independent depolarizing data noise with probabilities `(I,X,Y,Z)=(1-p,p/3,p/3,p/3)`, followed by one perfect measurement round and perfect correction. Reported intervals are 95% Wilson intervals. These are code-capacity experiments and cannot estimate a circuit-level threshold. No Pauli-frame propagation, measurement faults, gate faults, or repeated rounds are modeled.

## Validation

The test suite checks all X/Y/Z errors on every wire for several complex logical states of the Shor and five-qubit codes; coherent single-qubit rotations with projective recovery; PennyLane/reference Shor encoder equivalence; binary rank versus real rank; general HGP dimensions with rank-deficient seeds; CSS commutation and distances; all single errors for the 58-qubit HGP; reproducible Monte Carlo; and zero-syndrome logical failures. This provides reproducible numerical checks of established formulas, not a substitute for their mathematical proofs.

## Sources

- [IBM Quantum Learning: stabilizer codes](https://quantum.cloud.ibm.com/learning/en/courses/foundations-of-quantum-error-correction/stabilizer-formalism/stabilizer-codes): Shor and five-qubit generator conventions.
- [IBM Quantum Learning: CSS codes](https://quantum.cloud.ibm.com/learning/en/courses/foundations-of-quantum-error-correction/quantum-code-constructions/css-codes): CSS compatibility and the Steane example.
- [PennyLane Codebook: quantum error correction](https://pennylane.ai/codebook/quantum-error-correction): pedagogical inspiration for error injection and Shor encoding.
- [Shor, Phys. Rev. A 52, R2493 (1995)](https://doi.org/10.1103/PhysRevA.52.R2493): original nine-qubit code.
- [Laflamme et al., Perfect Quantum Error Correction Code (1996)](https://arxiv.org/abs/quant-ph/9602019): five-qubit code.
- [Calderbank and Shor (1996)](https://arxiv.org/abs/quant-ph/9512032) and [Steane (1996)](https://arxiv.org/abs/quant-ph/9601029): CSS constructions.
- [Horsman et al., Surface code quantum computing by lattice surgery (2012), §7.1](https://arxiv.org/abs/1111.4022): rotated planar surface geometry.
- [Tillich and Zémor, Quantum LDPC codes with positive rate and minimum distance proportional to the square root of the blocklength (2014)](https://arxiv.org/abs/0903.0566): hypergraph-product construction and its theory. The notebook's repetition seeds do not satisfy the constant-rate conclusion of the paper's appropriate seed-family assumptions.

Course explanations and papers were consulted as conceptual sources; their solution code is not copied. The implementation deliberately uses transparent binary linear algebra so assumptions and failure criteria remain inspectable.
