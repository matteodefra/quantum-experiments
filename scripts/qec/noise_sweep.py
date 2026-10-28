#!/usr/bin/env python3
"""Code-capacity depolarizing noise sweep; seeded trials and Wilson intervals."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from quantum_lab.qec import (rotated_surface_code, hypergraph_product, repetition_checks,
                             steane_code, simulate_code_capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', choices=['surface', 'hgp13', 'hgp58'], default='surface')
    parser.add_argument('--shots', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output', type=Path, default=Path('results/qec'))
    args = parser.parse_args()
    choices = {'surface': rotated_surface_code(),
               'hgp13': hypergraph_product(repetition_checks(3), repetition_checks(3)),
               'hgp58': hypergraph_product(steane_code().hx, steane_code().hx)}
    code = choices[args.code]
    probabilities = np.array([.005, .01, .02, .04, .08, .12])
    rows = simulate_code_capacity(code, probabilities, shots=args.shots, seed=args.seed,
                                  max_weight=1 if args.code == 'hgp58' else None)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output/f'{args.code}_code_capacity.csv'
    for row in rows:
        row.update(seed=args.seed, code=args.code,
                   decoder='component_weight_1' if args.code == 'hgp58' else 'component_min_weight',
                   noise='iid_depolarizing_per_data_qubit_per_round')
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rate = np.array([r['failure_rate'] for r in rows])
    low, high = np.array([r['low'] for r in rows]), np.array([r['high'] for r in rows])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(probabilities, rate, yerr=[rate-low, high-rate], fmt='o-', capsize=4)
    ax.set(xlabel='Physical depolarizing probability p', ylabel='Recovery failure probability',
           title=f'{args.code}: ideal syndrome, {args.shots} trials, 95% Wilson intervals')
    fig.tight_layout()
    fig.savefig(args.output/f'{args.code}_code_capacity.png', dpi=160)
    print(f'Saved {csv_path} and its plot. No circuit-level threshold is inferred.')


if __name__ == '__main__':
    main()
