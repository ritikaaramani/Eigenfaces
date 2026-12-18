"""Regenerate every result with one command (owner: D).

    python run_all.py            full run, saved in results/
    python run_all.py --quick    short check that everything works, in results/quick/

Each step runs in its own process, so no step can affect another one's timing,
memory or warning settings. The run stops at the first step that fails.
"""

import subprocess
import sys
from pathlib import Path
from time import perf_counter

from eigenfaces import config, interfaces

ROOT = Path(__file__).resolve().parent


def steps(quick):
    out = ROOT / config.RESULTS_DIR / ("quick" if quick else "")
    flag = ["--quick"] if quick else []
    return [
        ("Unit tests", ["-m", "pytest", "tests", "-q"]),
        ("Sample faces and split checks", ["-m", "eigenfaces.data", str(out)]),
        ("Eigenfaces and orthogonality", ["-m", "eigenfaces.snapshot", str(out)]),
        ("Accuracy against k", ["-m", "experiments.accuracy_vs_k", *flag]),
        ("Robustness", ["-m", "experiments.robustness", *flag]),
        ("1/sigma amplification", ["-m", "experiments.amplification", *flag]),
        ("Benchmark", ["-m", "experiments.benchmark", *flag]),
        ("Comparison table and plots", ["-m", "experiments.make_table", *flag]),
    ]


def report_status(quick):
    stubs = interfaces.stubs_in_use()
    if stubs:
        print("*** TEMPORARY STUBS STILL IN USE. ALL RESULTS ARE NOT FINAL:")
        for s in stubs:
            print(f"***   {s}")
    if quick:
        print("*** QUICK MODE. ALL RESULTS ARE NOT FINAL.")
    if not stubs and not quick:
        print("No stubs in use, full run: these results are final.")


def main():
    if set(sys.argv[1:]) - {"--quick"}:
        sys.exit(__doc__)
    quick = "--quick" in sys.argv
    report_status(quick)
    begin = perf_counter()
    todo = steps(quick)
    for number, (name, command) in enumerate(todo, 1):
        print(f"\n===== {number}/{len(todo)} {name} =====", flush=True)
        start = perf_counter()
        code = subprocess.run([sys.executable, *command], cwd=ROOT).returncode
        if code:
            sys.exit(f"\nSTOPPED: step '{name}' failed (exit code {code}). "
                     "Results from later steps were not updated.")
        print(f"----- done in {perf_counter() - start:.0f}s", flush=True)
    print(f"\nFinished in {(perf_counter() - begin) / 60:.1f} minutes. "
          f"Results are in {ROOT / config.RESULTS_DIR / ('quick' if quick else '')}")
    report_status(quick)


if __name__ == "__main__":
    main()
