"""Run Grover, QPE, Shor order-finding and a two-dimensional HHL circuit."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from quantum_lab.algorithms import grover_probabilities, grover_prediction, phase_estimation, shor_factor, hhl_solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/algorithms"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    iterations = np.arange(9)
    successes = [grover_probabilities(3, 5, int(r))[5] for r in iterations]
    phase = .318
    phase_probs = phase_estimation(phase, 5)
    factors = shor_factor(seed=args.seed)
    hhl = hhl_solve()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(iterations, grover_prediction(3, iterations), label="Analytic")
    axes[0].scatter(iterations, successes, label="PennyLane", zorder=3)
    axes[0].set(xlabel="Grover iterations", ylabel="Target probability", title="More iterations can hurt")
    axes[0].legend()
    axes[1].bar(np.arange(32) / 32, phase_probs, width=.025)
    axes[1].axvline(phase, color="coral", label="True phase")
    axes[1].set(xlabel="Estimated phase", ylabel="Probability", title="Finite-precision QPE")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output / "grover_qpe.png", dpi=160)
    summary = {"seed": args.seed, "shor_factors": factors["factors"],
               "shor_attempts": factors["attempts"], "hhl_fidelity": hhl["fidelity"],
               "hhl_success_probability": hhl["success_probability"],
               "hhl_direction_residual": hhl["direction_residual"]}
    (args.output / "algorithm_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
