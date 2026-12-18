"""Time and peak memory of all three methods as d and n grow (owner: D).

Run:  python -m experiments.benchmark [--quick]

Writes benchmark.csv and environment.json. make_table.py turns them into the
comparison table and plots.
"""

import json
import platform
import sys
import tracemalloc
import warnings
from importlib.metadata import version
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from eigenfaces import config, data, interfaces, shared
from experiments import common


# ------------------------------------------------------------ environment

def cpu_name():
    if sys.platform == "win32":
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def os_name():
    # Older Pythons call Windows 11 "10"; its build numbers start at 22000.
    if sys.platform == "win32" and sys.getwindowsversion().build >= 22000:
        return "Windows 11"
    return f"{platform.system()} {platform.release()}"


def environment():
    """What the timings depend on. Contains no user or computer name."""
    memory = psutil.virtual_memory()
    return {
        "cpu": cpu_name(),
        "cores": psutil.cpu_count(logical=False),
        "ram_gb": round(memory.total / 1e9, 1),
        "ram_available_gb_at_start": round(memory.available / 1e9, 1),
        "os": os_name(),
        "python": platform.python_version(),
        "blas": [f"{b['internal_api']} {b['version']}, {b['num_threads']} thread(s)"
                 for b in threadpool_info() if b["user_api"] == "blas"],
        "libraries": {name: version(name) for name in
                      ("numpy", "scipy", "scikit-learn", "scikit-image", "matplotlib")},
        "k": config.HEADLINE_K, "tol": config.TOL, "max_iter": config.MAX_ITER,
        "stubs_in_use": interfaces.stubs_in_use(),
    }


# ----------------------------------------------------------------- memory

def estimated_memory(method, n, d):
    """Rough bytes needed beyond X, before running.

    Method 1 needs C (d x d), and briefly a second copy while C is divided by
    n - 1. The other methods need only a few n x d and n x n arrays. The np.linalg
    stub for Method 1 also needs about 3 more d x d arrays of workspace.
    """
    need = 8 * (4 * n * d + 2 * n * n)
    if method == "covariance":
        need += 8 * 2 * d * d
        if hasattr(interfaces.pca_covariance, "stub_for"):
            need += 8 * 3 * d * d
    return need


def memory_limit():
    """Use only part of the free memory, so the computer never starts swapping
    to disk, which would ruin the timings."""
    return config.MEMORY_FRACTION * psutil.virtual_memory().available


# ------------------------------------------------------------ measurement

def measure(pca_fit, X, k, repeats):
    """Median time over `repeats` fits after a warm-up, and peak memory.

    Memory is measured in a separate run, because tracemalloc slows code down.
    X already exists, so the peak counts only what the method itself allocates.
    """
    pca_fit(X, k)                       # warm-up: caches, lazy library loading
    runs = []
    for _ in range(repeats):
        shared.reset_last_fit()
        start = perf_counter()
        pca_fit(X, k)
        total = perf_counter() - start
        runs.append((total, shared.last_fit["seconds"].get("form", 0.0),
                     shared.last_fit["seconds"].get("solve", 0.0)))
    iterations = shared.last_fit["iterations"]      # same every run: fixed seeds

    tracemalloc.start()
    try:
        pca_fit(X, k)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    totals, form, solve = np.array(runs).T
    return dict(seconds=float(np.median(totals)), seconds_min=float(totals.min()),
                seconds_max=float(totals.max()), form_seconds=float(np.median(form)),
                solve_seconds=float(np.median(solve)), iterations=iterations,
                peak_mb=peak / 1e6)


EMPTY = dict.fromkeys(("seconds", "seconds_min", "seconds_max", "form_seconds",
                       "solve_seconds", "iterations", "peak_mb"))


def run_case(sweep, X, repeats, k=config.HEADLINE_K):
    """One row per method for this matrix. Sizes that won't fit are recorded."""
    n, d = X.shape
    rows = []
    for method, pca_fit in interfaces.pca_methods().items():
        need, limit = estimated_memory(method, n, d), memory_limit()
        row = dict(sweep=sweep, method=method, n=n, d=d, k=k, repeats=repeats,
                   status="ok", estimated_mb=need / 1e6)
        if need > limit:
            row["status"] = "skipped"
            row.update(EMPTY, reason=f"needs about {need / 1e6:.0f} MB; "
                                     f"limit was {limit / 1e6:.0f} MB")
            print(f"  {sweep} n={n:5d} d={d:6d} {method:11s} SKIPPED: {row['reason']}",
                  flush=True)
        else:
            row.update(measure(pca_fit, X, k, repeats), reason="")
            count = row["iterations"]
            print(f"  {sweep} n={n:5d} d={d:6d} {method:11s}"
                  f"{row['seconds']:9.4f}s (form {row['form_seconds']:.4f}, "
                  f"solve {row['solve_seconds']:.4f})  "
                  f"iterations {'not recorded' if count is None else count}  "
                  f"peak {row['peak_mb']:.1f} MB", flush=True)
        rows.append(row)
    return rows


def random_rows(X, n, seed=0):
    """n rows in random order, so a small sample still has many people in it."""
    return X[np.random.default_rng(seed).permutation(len(X))[:n]]


def run(short):
    sides = config.BENCH_SHORT_SIDES if short else config.SCALING_SIDES
    n_values = config.BENCH_SHORT_N_VALUES if short else config.BENCH_N_VALUES
    repeats = config.BENCH_SHORT_REPEATS if short else config.BENCH_REPEATS
    rows = []

    # Vary d with n fixed. Upsampled sizes are fine here: only time matters.
    olivetti = data.load_olivetti()
    for side in sides:
        X = data.resize_faces(olivetti, (side, side)).X
        rows += run_case("d", random_rows(X, config.BENCH_FIXED_N), repeats)

    # Vary n with d fixed. LFW has more images, so n can cover a wider range.
    lfw = data.load_lfw()
    if short:
        lfw = data.resize_faces(lfw, config.BENCH_SHORT_LFW_SHAPE)
    for n in n_values:
        rows += run_case("n", random_rows(lfw.X, n), repeats)
    return rows


def main(quick=False):
    common.start(quick)
    stubs = interfaces.stubs_in_use()
    short = quick or bool(stubs)
    if stubs and not quick:
        print("Stubs in use: running the SHORT benchmark instead of the full one.")
    if short:
        print("These timings are NOT FINAL. Draw no conclusions from them.")
    warnings.simplefilter("error", interfaces.FewerComponentsWarning)   # k must fit
    with threadpool_limits(limits=config.BLAS_THREADS, user_api="blas"):
        env = environment()
        rows = run(short)
    env["benchmark"] = "short" if short else "full"
    (common.results_dir() / "environment.json").write_text(
        json.dumps(env, indent=2), encoding="utf-8")
    common.save_csv("benchmark.csv", rows)
    print(f"saved {common.results_dir() / 'environment.json'}")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
