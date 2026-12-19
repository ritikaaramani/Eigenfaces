"""Regenerate every result with one command (owner: D).

    python run_all.py            full run, saved in results/
    python run_all.py --quick    short check that everything works, in results/quick/

Each step runs in its own Python process, so no step can change another one's
timings, memory or warning settings. The run stops at the first step that fails.
"""

import subprocess
import sys
from pathlib import Path

from eigenfaces import interfaces

QUICK = ["--quick"] if "--quick" in sys.argv else []
OUT = "results/quick" if QUICK else "results"
ROOT = Path(__file__).resolve().parent         # run every step from the project folder

COMMANDS = [
    ["-m", "pytest", "tests", "-q"],
    ["-m", "eigenfaces.data", OUT],                     # sample faces, split checks
    ["-m", "experiments.accuracy_vs_k", *QUICK],
    ["-m", "experiments.robustness", *QUICK],
    ["-m", "experiments.amplification", *QUICK],
    ["-m", "experiments.stability", *QUICK],           # A: kappa, rank, float32
    ["-m", "experiments.validation_plot"],             # no --quick option: always full
    ["-m", "experiments.benchmark", *QUICK],
    ["-m", "experiments.make_table", *QUICK],
]

for number, command in enumerate(COMMANDS, 1):
    print(f"\n===== step {number} of {len(COMMANDS)}: {' '.join(command)} =====", flush=True)
    # sys.executable is this same Python, so the .venv is used for every step.
    if subprocess.run([sys.executable, *command], cwd=ROOT).returncode != 0:
        sys.exit(f"STOPPED: step {number} failed. Later results were not updated.")

stubs = interfaces.stubs_in_use()
if stubs or QUICK:
    print("\nNOT FINAL:", "; ".join(stubs) or "", "(quick mode)" if QUICK else "")
else:
    print("\nfinal: no stubs in use, full run.")
