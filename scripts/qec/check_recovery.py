#!/usr/bin/env python3
"""Exhaust all single-qubit Pauli errors of Shor/five-qubit codes; save a report."""
import argparse
import json
from pathlib import Path
import numpy as np
from quantum_lab.qec import shor_code, five_qubit_code, apply_pauli, single_pauli_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/qec/recovery.json'))
    args = parser.parse_args()
    amplitudes = np.array([np.cos(.43), np.exp(.79j)*np.sin(.43)])
    records = []
    for code in [shor_code(), five_qubit_code()]:
        original = code.encode(amplitudes)
        for error in single_pauli_errors(code.n):
            corrupted = apply_pauli(original, error)
            fidelity = float(abs(np.vdot(original, code.recover(corrupted)))**2)
            assert np.isclose(fidelity, 1, atol=1e-10)
            records.append(dict(code=code.name, error=error,
                                syndrome=code.syndrome(error), fidelity=fidelity))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2)+'\n')
    print(f'Validated {len(records)} single-qubit Pauli errors. Report: {args.output}')


if __name__ == '__main__':
    main()
