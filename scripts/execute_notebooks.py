"""Execute notebooks in fresh kernels using this Python interpreter.

Run from the project root:
    python scripts/execute_notebooks.py
    python scripts/execute_notebooks.py --in-place
    python scripts/execute_notebooks.py notebooks/01_gates_protocols.ipynb
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", type=Path)
    parser.add_argument("--in-place", action="store_true", help="Save outputs in source notebooks")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/executed_notebooks")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout per cell in seconds")
    args = parser.parse_args()
    paths = args.notebooks or sorted((ROOT / "notebooks").glob("*.ipynb"))
    if not paths:
        parser.error("No notebooks found")
    if args.timeout <= 0:
        parser.error("Timeout must be positive")
    # Keep the small examples polite on laptops and CI workers.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/matplotlib"))
    os.environ.setdefault("IPYTHONDIR", str(ROOT / "work/ipython"))
    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "versions": {},
        "notebooks": [],
    }
    for name in ["numpy", "scipy", "pennylane", "qutip", "jax", "nbclient"]:
        try:
            report["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["versions"][name] = "not installed"
    try:
        for path in paths:
            path = path.resolve()
            nb = nbformat.read(path, as_version=4)
            nbformat.validate(nb)
            for cell in nb.cells:
                if cell.cell_type == "code":
                    cell.outputs = []
                    cell.execution_count = None
            # Avoid accidentally using a globally registered Python kernel.
            km = AsyncKernelManager(kernel_name="python3")
            km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
            client = NotebookClient(nb, timeout=args.timeout, km=km,
                                    resources={"metadata": {"path": str(ROOT)}})
            start = time.perf_counter()
            print(f"Running {path.name} ...", flush=True)
            entry = {"notebook": path.name}
            try:
                client.execute(cleanup_kc=True)
                entry["status"] = "passed"
                dest = path if args.in_place else args.output_dir / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                nbformat.write(nb, dest)
            except Exception:
                entry["status"] = "failed"
                raise
            finally:
                entry["seconds"] = round(time.perf_counter() - start, 3)
                report["notebooks"].append(entry)
            print(f"  passed in {entry['seconds']:.1f}s", flush=True)
    finally:
        report_path = ROOT / "results/notebook_execution.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
