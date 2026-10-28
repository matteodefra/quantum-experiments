#!/usr/bin/env python3
"""Fit a drive parameter through JAX-differentiable unitary dynamics."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/dynamics'))
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    try:
        import jax
    except ImportError as error:
        raise SystemExit('Install optional JAX support: python -m pip install -e ".[jax]"') from error
    jax.config.update('jax_enable_x64', True)
    from quantum_lab.dynamics.differentiable import exact_rabi_probability, probability_curve, fit_drive
    args.output.mkdir(parents=True, exist_ok=True)
    times = np.linspace(0, 3, 31)
    true_drive, detuning, shots = 1.25, 0.7, 1000
    exact = exact_rabi_probability(true_drive, detuning, times)
    observations = np.random.default_rng(args.seed).binomial(shots, exact) / shots
    fit, loss = fit_drive(times, observations, detuning=detuning)
    if not fit.success:
        raise RuntimeError(str(fit.message))
    fitted = np.asarray(probability_curve(fit.x[0], detuning, times))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(times, exact, label='Exact reference')
    axes[0].scatter(times, observations, s=14, label=f'{shots} shots per time')
    axes[0].plot(times, fitted, '--', label='Fitted model')
    axes[0].set(xlabel='Time', ylabel='P(1)', title='Drive calibration')
    axes[0].legend()
    axes[1].semilogy(loss, 'o-')
    axes[1].set(xlabel='Objective evaluation', ylabel='Mean squared error', title='Local optimizer trace')
    fig.tight_layout()
    fig.savefig(args.output / 'drive_fit.png', dpi=170)
    plt.close(fig)
    summary = {'seed': args.seed, 'true_drive': true_drive, 'fitted_drive': float(fit.x[0]),
               'detuning': detuning, 'shots_per_time': shots, 'loss': float(fit.fun),
               'optimizer_success': bool(fit.success), 'trotter_steps': 64}
    (args.output / 'drive_fit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
