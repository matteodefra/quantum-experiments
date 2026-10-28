#!/usr/bin/env python3
"""Run a small reproducible evolution and convergence benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from quantum_lab.dynamics import (
    ising_terms, zero_state, exact_evolution, qutip_evolution,
    trotter_evolution, half_chain_entropy, expectation, pauli_word,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qubits', type=int, default=4, choices=range(2, 7))
    parser.add_argument('--output', type=Path, default=Path('results/dynamics'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    terms = ising_terms(args.qubits, 1.0, 0.7)
    psi0 = zero_state(args.qubits)
    times = np.linspace(0, 3, 91)
    states = exact_evolution(sum(terms), psi0, times)
    solved = qutip_evolution(sum(terms), psi0, times)
    mz = sum(pauli_word('I'*j + 'Z' + 'I'*(args.qubits-j-1))
             for j in range(args.qubits)) / args.qubits
    steps = np.array([4, 8, 16, 32, 64])
    target = states[-1]
    errors = {order: [float(np.linalg.norm(trotter_evolution(terms, psi0, times[-1],
                          int(n), order) - target)) for n in steps] for order in (1, 2, 4)}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(times, expectation(states, mz), label='Exact magnetization')
    axes[0].plot(times[::5], expectation(solved, mz)[::5], '.', label='QuTiP')
    axes[0].set(xlabel='Time (J⁻¹)', ylabel='Mean Z', title='Ising dynamics')
    axes[0].legend()
    axes[1].plot(times, [half_chain_entropy(s, args.qubits) for s in states])
    axes[1].set(xlabel='Time (J⁻¹)', ylabel='Entropy (bits)', title='Entanglement across middle cut')
    for order, values in errors.items():
        axes[2].loglog(steps, values, 'o-', label=f'Order {order}')
    axes[2].set(xlabel='Number of steps', ylabel='State vector error', title='Product-formula convergence')
    axes[2].set_xticks(steps, labels=[str(value) for value in steps])
    axes[2].xaxis.set_minor_locator(NullLocator())
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(args.output / 'evolution.png', dpi=170)
    plt.close(fig)
    summary = {'qubits': args.qubits, 'qubits_boundary': 'open', 'coupling': 1.0,
               'field': 0.7, 'total_time': float(times[-1]), 'steps': steps.tolist(),
               'trotter_state_errors': errors,
               'qutip_max_state_error': float(np.max(np.linalg.norm(solved-states, axis=1)))}
    (args.output / 'evolution.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
