#!/usr/bin/env python3
"""Runs Tasks 1-5 and executes the notebook.

    python run_all.py             # everything (~10 min)
    python run_all.py --no-seq    # without the PyTorch models
    python run_all.py --from 3    # start at Task 3
    python run_all.py --to 1      # only Task 1
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    (1, "scripts/01_data_preprocessing.py", []),
    (2, "scripts/02_degradation_modeling.py", []),  # skips its LSTM without PyTorch
    (3, "scripts/03_anomaly_detection.py", []),
    (4, "scripts/04_rul_estimation.py", ["--no-seq"]),
    (5, "scripts/05_pack_scaling.py", []),
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-seq", action="store_true", help="skip the PyTorch sequence models")
    p.add_argument("--from", dest="start", type=int, default=1, help="first task to run (1-5)")
    p.add_argument("--to", dest="stop", type=int, default=5, help="last task to run (1-5)")
    p.add_argument("--no-notebook", action="store_true", help="do not execute notebooks/visualization.ipynb")
    args = p.parse_args()
    t0 = time.time()
    for n, script, seq_flag in STEPS:
        if n < args.start or n > args.stop:
            continue
        cmd = [sys.executable, str(ROOT / script)] + (seq_flag if args.no_seq else [])
        print(f"\n=== Task {n}: {script} ===", flush=True)
        t1 = time.time()
        if subprocess.call(cmd, cwd=ROOT) != 0:
            print(f"Task {n} failed - stopping")
            return 1
        print(f"=== Task {n} finished in {time.time() - t1:.0f} s ===", flush=True)
    if not args.no_notebook and args.stop >= 5:
        nb = ROOT / "notebooks" / "visualization.ipynb"
        print("\n=== executing notebooks/visualization.ipynb ===", flush=True)
        rc = subprocess.call([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                              "--ExecutePreprocessor.timeout=600", str(nb)], cwd=ROOT)
        if rc != 0:
            print("notebook execution failed (is jupyter / nbconvert installed?) - the figures are still in outputs/")
    print(f"\nAll done in {time.time() - t0:.0f} s. Results and figures: outputs/, report: report/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
