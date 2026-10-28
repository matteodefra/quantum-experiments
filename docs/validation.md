# Validation record

Prepared and executed on **28 October 2026**, using Python 3.12.3 on Linux x86_64. This records local checks; the included GitHub Actions workflow has not been run on a hosted repository here.

## Reproduce

```bash
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m pytest -q
python -m ruff check src scripts tests
python scripts/execute_notebooks.py
```

The environment snapshot includes PennyLane 0.45.1, QuTiP 5.3.1, JAX 0.7.2, NumPy 2.5.4 and SciPy 1.18.1. `pip check` reported no broken requirements. Editable installation and wheel construction succeeded. The lock is a tested environment snapshot, not a guarantee of identical wheels on every operating system. Python 3.11/3.13 are allowed by package metadata but were not tested here.

## Automated checks

**50 tests passed.** The compact transcript is [test_summary.txt](../results/test_summary.txt). Ruff reported no issues. The two upstream PennyLane/JAX deprecation warnings in pytest do not indicate numerical test failures; they can be inspected by running without `--disable-warnings`.

Every notebook ran top to bottom in a fresh Jupyter kernel. Their saved plots and outputs are real execution results. Per-notebook durations and library versions are recorded in [notebook_execution.json](../results/notebook_execution.json). All six standalone experiment scripts also ran, including surface, 13-qubit and 58-qubit qLDPC noise-sweep variants. Default notebook execution took about half a minute on the preparation environment; installation, startup and hardware differences can dominate on another machine.

| Track | Independent evidence |
|---|---|
| Protocols | Random complex input states, all four teleportation branches, every dense-coded message, analytic depolarizing-channel fidelity |
| Grover and QPE | All eight marked states at several iteration counts; QPE compared with a finite Fourier-sum reference including off-grid and negative phases |
| Shor factoring | Modular permutation action/unitarity, four expected order peaks, successful and unsuccessful sampled outcomes, validation by modular exponentiation |
| HHL | Exact-grid success probability against C²‖A⁻¹b‖², complex inputs, classical solution fidelity, mixed off-grid output and conditional residuals |
| QEC | Every single-qubit Pauli on several logical states, coherent projective recovery, degeneracy, binary ranks, residual stabilizer membership, invalid-check rejection |
| Surface/qLDPC | CSS commutation, low-weight distance search, known logical strings, rank-deficient HGP seeds, every single error on a 58-qubit example, seeded noise sampling |
| Dynamics | Analytic Rabi oscillations, exact exponentials versus QuTiP, norm preservation, first/second/fourth-order convergence, dephasing rate convention |
| JAX | Autodiff versus finite differences, exact Rabi reference under mesh refinement, ideal and finite-shot drive fits |

## Example measured results

- Shor order finding with `N=15`, `a=2`, seed 7: the first phase sample was 1/2 and was rejected; the next was 3/4, yielding validated order 4 and factors **3 and 5**.
- Exact-grid HHL example: solution-state fidelity **0.9999999999999998**, ancilla success probability **0.15625**, and classically rescaled solution-direction residual **3.8×10⁻¹⁶**. The residual applies to the explicitly reported clock-zero branch; in this exact-grid example the clock resets and the branches coincide.
- Shor/five-qubit recovery script: **42 single-qubit Pauli errors** checked. The full test suite repeats those errors for several logical superpositions.
- Four-qubit Ising runner: QuTiP's maximum state-vector discrepancy from the exact reference was **3.3×10⁻⁹** over the selected time grid.
- Notebook product-formula fine-grid slopes were approximately **1.00, 2.00 and 4.00** for the first-, second- and fourth-order formulas. Slopes refer to state-vector norm error at fixed total time, not infidelity or equal gate cost.
- JAX fit: ideal observations recovered drive approximately **1.250020** from true value **1.25**. A seed-17 dataset with 1,000 shots per time recovered **1.251208**. These single fits are not a parameter-confidence interval.

Machine-readable numerical results and the scripts that produce them are included under `results/` and `scripts/`.

## Adversarial review

Three parallel implementation/review tracks cross-checked one another. Additional independent checks included full Pauli enumeration up to weight three for the small codes, three noncommuting Hamiltonian blocks in the Suzuki routines, analytic Rabi derivatives, random complex-eigenbasis HHL instances, and six modular-order QPE spectra. Review found and fixed a constructor check that had allowed phase-inconsistent redundant stabilizers. The single-logical-qubit statevector constructor now requires exactly `n−1` independent generators; general CSS matrices still correctly support redundant rows.

A coherent-error plot initially had an unusually noisy 250-trial sample. The random sequence was independently reproduced, the same seed was retained, and the sample size was increased to 2,000 with Wilson intervals. This changes sampling precision, not the physical model or the claimed recovery behavior.

All algorithms and code constructions are established methods cited in the notebooks and reference notes. These tests validate the implemented finite examples; they do not prove arbitrary-size correctness, threshold performance, a scalable decoder, or a new research result.
