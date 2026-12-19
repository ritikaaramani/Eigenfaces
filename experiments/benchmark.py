"""Time and peak memory of all three PCA methods as d and n grow (owner: D).

Run:  python -m experiments.benchmark [--quick]

Writes benchmark.csv and environment.json; make_table.py turns them into the
comparison table and plots.

Each row is added to benchmark.csv as soon as it is measured, so a crash loses at
most the fit in progress. Run it again and it skips every (sweep, method, n, d)
already in the file. Delete benchmark.csv by hand before a deliberate fresh run,
so rows from different code or settings are never mixed.
"""

import csv
import json
import platform
import sys
import tracemalloc
import warnings
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from eigenfaces import config, data, interfaces, shared
from experiments import common


def environment():
    """What the timings depend on: machine, versions, settings. No user names."""
    return {"cpu": platform.processor(),
            "cores": psutil.cpu_count(logical=False),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "os": f"{platform.system()} {platform.version()}",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "blas_threads": config.BLAS_THREADS,
            "k": config.HEADLINE_K,
            "stubs_in_use": interfaces.stubs_in_use(),
            "seeds": config.SEEDS, "k_values": config.K_VALUES,
            "settings": config.REDUCED_SETTINGS}


def memory_guard(method, n, d):
    """Skip reason if the fit would need more than MEMORY_FRACTION of free RAM, else "".
    Estimate in bytes (8 per float64): a few n x d and n x n arrays for every method,
    plus about 5 d x d arrays for Method 1 (C, a copy, and solver workspace)."""
    need = 8 * (4 * n * d + 2 * n * n)
    if method == "covariance":
        need += 8 * 5 * d * d
    limit = config.MEMORY_FRACTION * psutil.virtual_memory().available
    if need > limit:
        return f"needs about {need / 1e6:.0f} MB, limit {limit / 1e6:.0f} MB"
    return ""


def time_fit(pca_fit, X, k, repeats):
    """One warm-up fit, then the median over `repeats` fits of the total time and of
    the "form" and "solve" stages the method records itself (see shared.py).
    Cost: repeats + 1 fits."""
    pca_fit(X, k)                               # warm-up: caches, lazy imports
    total, form, solve = [], [], []
    for _ in range(repeats):
        shared.reset_last_fit()
        start = perf_counter()
        pca_fit(X, k)
        total.append(perf_counter() - start)
        form.append(shared.last_fit["seconds"].get("form", 0.0))
        solve.append(shared.last_fit["seconds"].get("solve", 0.0))
    return dict(seconds=np.median(total), form_seconds=np.median(form),
                solve_seconds=np.median(solve),
                iterations=shared.last_fit["iterations"])   # fixed seeds: same each run


def peak_memory_mb(pca_fit, X, k):
    """Largest amount of memory the fit allocates beyond X, in MB. A separate run,
    because tracemalloc slows the code down and would spoil the timings."""
    tracemalloc.start()
    pca_fit(X, k)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1e6


def saved_keys():
    """(sweep, method, n, d) of every row already in benchmark.csv; empty if no file."""
    if not (common.results_dir() / "benchmark.csv").exists():
        return set()
    # load_csv reads numbers back as floats: turn n and d back into ints.
    return {(r["sweep"], r["method"], int(r["n"]), int(r["d"]))
            for r in common.load_csv("benchmark.csv")}


def append_row(row):
    """Add one row to benchmark.csv, with the same columns as common.save_csv.
    The header is written only when the file is new."""
    path = common.results_dir() / "benchmark.csv"
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*row, "final"])
        if is_new:
            writer.writeheader()
        writer.writerow({**row, "final": common.is_final()})


def run_case(sweep, X, repeats, k=config.HEADLINE_K, done=None):
    """One CSV row per method for this data matrix; a skipped size is recorded too.
    With done (the saved keys), a case already saved is not run again and each new
    row is appended to benchmark.csv at once. Without it nothing is saved (tests)."""
    n, d = X.shape
    rows = []
    for method, pca_fit in interfaces.pca_methods().items():
        if done is not None and (sweep, method, n, d) in done:
            print(f"  {sweep}: n={n:5d} d={d:6d} {method:10s} already saved", flush=True)
            continue
        row = dict(sweep=sweep, method=method, n=n, d=d, k=k, status="ok", reason="",
                   seconds=None, form_seconds=None, solve_seconds=None,
                   iterations=None, peak_mb=None)
        row["reason"] = memory_guard(method, n, d)
        if row["reason"]:
            row["status"] = "skipped"
        else:
            row.update(time_fit(pca_fit, X, k, repeats))
            row["peak_mb"] = peak_memory_mb(pca_fit, X, k)
        print(f"  {sweep}: n={n:5d} d={d:6d} {method:10s} {row['status']:8s}"
              f"{row['seconds'] or 0:9.4f} s  {row['reason']}", flush=True)
        if done is not None:
            append_row(row)
        rows.append(row)
    return rows


def first_rows(X, n):
    """n rows in a fixed random order, so a small sample still has many people."""
    order = np.random.default_rng(0).permutation(len(X))
    return X[order[:n]]


def run(short):
    """d sweep: Olivetti resized to each side, n fixed. n sweep: LFW, d fixed.
    Upsampled Olivetti is fine here: only time and memory are measured."""
    sides = config.BENCH_SHORT_SIDES if short else config.SCALING_SIDES
    n_values = config.BENCH_SHORT_N_VALUES if short else config.BENCH_N_VALUES
    repeats = config.BENCH_SHORT_REPEATS if short else config.BENCH_REPEATS
    done = saved_keys()
    rows = []
    olivetti = data.load_olivetti()
    for side in sides:
        X = data.resize_faces(olivetti, (side, side)).X
        rows += run_case("d", first_rows(X, config.BENCH_FIXED_N), repeats, done=done)
    lfw = data.load_lfw()
    shape = config.BENCH_SHORT_LFW_SHAPE if short else config.BENCH_LFW_SHAPE
    lfw = data.resize_faces(lfw, shape)         # smaller d keeps Method 2 affordable
    for n in n_values:
        rows += run_case("n", first_rows(lfw.X, n), repeats, done=done)
    return rows


def main(quick=False):
    common.start(quick)
    short = quick or bool(interfaces.stubs_in_use())  # stubs: no point in a long run
    if short:
        print("Short benchmark. These timings are NOT FINAL.")
    # Every method must return all k columns, or the timings are not comparable.
    warnings.simplefilter("error", interfaces.FewerComponentsWarning)
    with threadpool_limits(limits=config.BLAS_THREADS, user_api="blas"):
        run(short)
    env = environment()
    env["benchmark"] = "short" if short else "full"
    path = common.results_dir() / "environment.json"
    path.write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(f"saved {path} and {common.results_dir() / 'benchmark.csv'}")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
