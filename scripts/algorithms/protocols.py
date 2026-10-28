"""Run protocol checks and save a Bell-resource noise experiment."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from quantum_lab.algorithms import noisy_teleport, superdense, teleport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/algorithms"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    state = np.array([np.sqrt(.3), np.exp(.7j) * np.sqrt(.7)])
    fidelity = float(np.vdot(state, teleport(state) @ state).real)
    assert np.isclose(fidelity, 1)
    for a in range(2):
        for b in range(2):
            assert np.argmax(superdense((a, b))) == 2 * a + b
    rates = np.linspace(0, .75, 31)
    fidelities = [np.vdot(state, noisy_teleport(state, p) @ state).real for p in rates]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rates, fidelities, "o", ms=4, label="Density-matrix circuit")
    ax.plot(rates, 1 - 2 * rates / 3, label=r"$1-2p/3$")
    ax.set(xlabel="Bell-pair depolarizing probability p", ylabel="Teleportation fidelity",
           title="Entanglement quality controls teleportation quality")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "teleportation_noise.png", dpi=160)
    np.savetxt(args.output / "teleportation_noise.csv", np.column_stack([rates, fidelities]),
               delimiter=",", header="depolarizing_probability,fidelity", comments="")
    print(f"Ideal fidelity={fidelity:.12f}; all four dense-coding messages passed.")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
