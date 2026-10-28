# Dynamics: conventions and limits

All modules use ℏ = 1 and `exp(-1j * H * t)`. Qubit 0 is the leftmost tensor factor. A single-qubit drive uses `H = (omega X + detuning Z)/2`; the Ising example instead uses `H = -J sum ZZ - h sum X`, with open boundaries. Frequencies are angular frequencies. For the chain's default `J=1`, time is measured in `1/J`.

The exact SciPy exponential and QuTiP ODE solution provide independent references. `qutip_evolution` requires a time grid that starts at zero because `sesolve` interprets the initial state at the first requested time. State-vector differences are compared in a common phase convention; the norm error used in convergence plots is not infidelity.

`core.py` implements Lie–Trotter order 1, symmetric Strang order 2, and the five-stage Suzuki order 4. Terms are applied in list order in the first-order formula. Matrix multiplication consequently places the first operation at the right. The fourth-order composition includes a negative central time interval, which is valid for these closed-system reversible generators. Do not apply it uncritically to dissipative semigroups. The observed convergence rate is a finite-grid numerical check, not a new theorem.

The dense reference implementation scales exponentially in qubit count. Built-in chain constructors are capped at eight qubits; notebooks use four. Exact matrix exponentials, dense blocks and state-vector simulations do not establish a quantum speedup. Higher order costs more exponentials per step. These plots compare step count, not equal gate budgets; a fair hardware study must account for synthesis, commutation grouping, connectivity and noise.

The optional JAX module keeps `steps` fixed, differentiates real control parameters through complex states and returns a real scalar loss. Enable `jax_enable_x64` at the top of the calling program for the numerical tolerances used here. A correct autodiff gradient is the gradient of the discretized simulator: refining the mesh is still necessary. Drive fitting is a local, bounded least-squares example with fixed detuning; positive drive resolves the sign ambiguity of population-only data. No claim of globally identifiable inverse dynamics is made.

The dephasing extension chooses `L=sqrt(gamma/2) Z`, giving `⟨X⟩=exp(-gamma t)` for initial `|+⟩`. This specifies the rate convention explicitly; using `sqrt(gamma) Z` doubles that decay rate.

## Learning sources and attribution

Implementations and prose in this project are original educational examples of established methods. They are inspired by, and should be read alongside:

- [QuTiP unitary and Lindblad dynamics guide](https://qutip.readthedocs.io/en/stable/guide/dynamics/dynamics-master.html): solver interfaces and collapse operators.
- [PennyLane: Exploring Trotterization](https://pennylane.ai/demos/exploring_trotterization): product-formula teaching sequence and higher-order composition.
- [JAX default dtypes and X64 flag](https://docs.jax.dev/en/latest/101/default_dtypes.html): numerical precision configuration.
- [JAX autodiff cookbook](https://docs.jax.dev/en/latest/301/cookbook.html): differentiation conventions and real-valued objectives with complex intermediates.
- M. Suzuki, *Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations*, Physics Letters A **146**, 319–323 (1990), [DOI](https://doi.org/10.1016/0375-9601(90)90962-N).

These examples make no novelty claim and are not a reproduction of any single course's code or benchmark.
