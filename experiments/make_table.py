"""Comparison table and log-log plots, made only from saved results (owner: D).

Run:  python -m experiments.make_table [--quick]
Needs accuracy_vs_k.csv, benchmark.csv and environment.json to exist already.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from eigenfaces import config
from eigenfaces.lsfit import fit_loglog
from experiments import common

METHODS = ("covariance", "svd", "snapshot")
NAMES = {"covariance": "1 Covariance", "svd": "2 Direct SVD", "snapshot": "3 Snapshot"}
STYLE = {"covariance": (common.BLUE, "o"), "svd": (common.ORANGE, "s"),
         "snapshot": (common.AQUA, "^")}

# From the big-O analysis: the exponent of d (n fixed) and of n (d fixed).
THEORY = {("d", "covariance"): 2, ("d", "svd"): 1, ("d", "snapshot"): 1,
          ("n", "covariance"): 1, ("n", "svd"): 2, ("n", "snapshot"): 2}
BIG_O = {
    "covariance": ("O(nd²) + O(d²k) per iteration", "O(d²)"),
    "svd": ("O(n²d) per sweep", "O(nd + n²)"),
    "snapshot": ("O(n²d) + O(n²k) per iteration", "O(n² + nd)"),
}


def part_seconds(row, part):
    """Total time, or one part of it. None if it was not measured."""
    if part == "total":
        return row["seconds"]
    if part == "solve per iteration":
        if not row["iterations"] or not row["solve_seconds"]:
            return None
        return row["solve_seconds"] / row["iterations"]
    return row[f"{part}_seconds"] or None


def fit_slopes(bench):
    """One fit per sweep, method and part.

    "total" is compared with the theory. The parts explain any difference: the
    snapshot solve is n x n whatever d is, so it adds a constant that flattens
    the total slope when d is small. Iteration counts can also change with size.
    """
    fits = []
    for sweep in ("d", "n"):
        for method in METHODS:
            rows = [r for r in bench if r["sweep"] == sweep and r["method"] == method
                    and r["status"] == "ok"]
            for part in ("total", "form", "solve", "solve per iteration"):
                seconds = [part_seconds(r, part) for r in rows]
                if len(rows) < 2 or None in seconds:
                    continue
                sizes = [r[sweep] for r in rows]
                fits.append((sweep, method, part, sizes, fit_loglog(sizes, seconds)))
    return fits


def slope_rows(fits):
    return [dict(sweep=sweep, method=method, part=part,
                 slope=fit.b, theory=THEORY[sweep, method] if part == "total" else None,
                 intercept=fit.a, r2=fit.r2, sizes=len(sizes),
                 residuals=" ".join(f"{r:+.3f}" for r in fit.residuals))
            for sweep, method, part, sizes, fit in fits]


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def percent(rows, value, **match):
    mean, std = common.mean_std(rows, value, k=config.HEADLINE_K, **match)
    return f"{mean:.1%} ± {std:.1%}"


def comparison(accuracy, bench, fits):
    """Return the report as markdown."""
    total = {(s, m): f for s, m, part, _, f in fits if part == "total"}

    # Compare time and memory at the largest d that every method could run.
    done = [{r["d"] for r in bench if r["sweep"] == "d" and r["method"] == m
             and r["status"] == "ok"} for m in METHODS]
    d_ref = max(set.intersection(*done))
    ref = {r["method"]: r for r in bench if r["sweep"] == "d" and r["d"] == d_ref}

    def slope(sweep, method):
        fit = total.get((sweep, method))
        if fit is None:
            return "too few sizes"
        return f"{fit.b:.2f} / {THEORY[sweep, method]} (R² {fit.r2:.3f})"

    rows = []
    for m in METHODS:
        count = ref[m]["iterations"]
        rows.append([
            NAMES[m],
            percent(accuracy, "accuracy", dataset="olivetti", method=m, metric="euclidean"),
            percent(accuracy, "accuracy", dataset="lfw", method=m, metric="euclidean"),
            f"{ref[m]['seconds']:.4f} s", BIG_O[m][0],
            f"{ref[m]['peak_mb']:.1f} MB", BIG_O[m][1],
            slope("d", m), slope("n", m),
            "not recorded" if count is None else f"{count:.0f}"])
    main = markdown_table(
        ["Method", "Olivetti accuracy", "LFW accuracy", "Time", "Time big-O",
         "Peak memory", "Memory big-O", "Slope vs d: measured / theory",
         "Slope vs n: measured / theory", "Iterations or sweeps"], rows)

    detail = []
    for name in ("olivetti", "lfw"):
        data = [r for r in accuracy if r["dataset"] == name]
        base = f"{common.mean_std(data, 'baseline')[0]:.1%}"
        for metric in config.METRICS:
            for m in METHODS:
                detail.append([name, metric, NAMES[m],
                               percent(data, "accuracy", method=m, metric=metric), base,
                               percent(data, "balanced_accuracy", method=m, metric=metric)
                               if name == "lfw" else "-"])
    detail = markdown_table(["Dataset", "Metric", "Method", "Accuracy",
                             "Majority baseline", "Balanced accuracy"], detail)

    skipped = [f"- {NAMES[r['method']]}, n = {r['n']:.0f}, d = {r['d']:.0f}: {r['reason']}"
               for r in bench if r["status"] == "skipped"]
    base = {n: common.mean_std(accuracy, "baseline", dataset=n)[0]
            for n in ("olivetti", "lfw")}
    return "\n\n".join([
        "## Comparison of the three methods", main,
        f"Accuracy: k = {config.HEADLINE_K}, Euclidean 1-NN, mean ± std over seeds. "
        f"Majority baseline: Olivetti {base['olivetti']:.1%}, LFW {base['lfw']:.1%}. "
        f"Time, memory and iterations: n = {ref['svd']['n']:.0f}, d = {d_ref:.0f}, "
        f"k = {ref['svd']['k']:.0f}. Memory is what the method allocates beyond X.",
        f"## Accuracy at k = {config.HEADLINE_K}, all metrics", detail,
        "## Sizes that were skipped", "\n".join(skipped) or "None."])


def log_axes(ax, sizes):
    """Log-log axes: x labelled at the sizes used, y at 1, 2, 5, 10, 20, ..."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes, [f"{s:.0f}" for s in sizes])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=20))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))


def plot_scaling(bench, fits, final):
    total = {(s, m): (sizes, f) for s, m, part, sizes, f in fits if part == "total"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex="col")
    for col, sweep in enumerate(("d", "n")):
        fixed = "n" if sweep == "d" else "d"
        for method in METHODS:
            rows = [r for r in bench if r["sweep"] == sweep and r["method"] == method
                    and r["status"] == "ok"]
            x = [r[sweep] for r in rows]
            color, marker = STYLE[method]
            dots = dict(color=color, marker=marker, ms=8, mec="white", lw=0)
            label = NAMES[method]
            if (sweep, method) in total:
                sizes, fit = total[sweep, method]
                label += f": slope {fit.b:.2f}, theory {THEORY[sweep, method]}"
                axes[0, col].plot(sizes, fit.predict(sizes), color=color, lw=2)
            axes[0, col].plot(x, [r["seconds"] for r in rows], label=label, **dots)
            axes[1, col].plot(x, [r["peak_mb"] for r in rows], label=NAMES[method],
                              **{**dots, "lw": 2})
        held = next(r[fixed] for r in bench if r["sweep"] == sweep)
        axes[0, col].set_title(f"Time against {sweep}, with {fixed} = {held:.0f} "
                               "(lines: least-squares fit)")
        axes[1, col].set_title(f"Peak memory against {sweep}, with {fixed} = {held:.0f}")
        axes[1, col].set_xlabel("pixels per image d" if sweep == "d"
                                else "number of training images n")
        sizes = sorted({r[sweep] for r in bench if r["sweep"] == sweep})
        for ax in axes[:, col]:
            log_axes(ax, sizes)
            ax.legend(loc="best")
    axes[0, 0].set_ylabel("median time (s)")
    axes[1, 0].set_ylabel("peak memory beyond X (MB)")
    common.save_figure(fig, "scaling.png", "How time and memory grow", data_final=final)


def plot_stages(bench, final):
    """Forming the matrix and solving it, separately, for Methods 1 and 3."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True, sharex="col")
    for row, method in zip(axes, ("covariance", "snapshot")):
        matrix = "C (d x d)" if method == "covariance" else "G (n x n)"
        for ax, sweep in zip(row, ("d", "n")):
            rows = [r for r in bench if r["sweep"] == sweep and r["method"] == method
                    and r["status"] == "ok"]
            x = [r[sweep] for r in rows]
            for part, label, color, marker in (
                    ("form", f"form {matrix}", common.BLUE, "o"),
                    ("solve", "eigensolver", common.ORANGE, "s")):
                ax.plot(x, [r[f"{part}_seconds"] for r in rows], color=color,
                        marker=marker, ms=7, mec="white", label=label)
            log_axes(ax, sorted({r[sweep] for r in bench if r["sweep"] == sweep}))
            ax.set_title(f"{NAMES[method]}, against {sweep}")
            ax.legend(loc="best")
        row[0].set_ylabel("median time (s)")
    for ax, label in zip(axes[1], ("pixels per image d", "number of training images n")):
        ax.set_xlabel(label)
    common.save_figure(fig, "stages.png", "Where Methods 1 and 3 spend their time",
                       data_final=final)


def main(quick=False):
    common.start(quick)
    out = common.results_dir()
    accuracy = common.load_csv("accuracy_vs_k.csv")
    bench = common.load_csv("benchmark.csv")
    env = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    # Judge by how the saved numbers were made, not only by the code as it is
    # now: old stub results must not turn "final" when the stubs are replaced.
    final = common.is_final() and all(r["final"] for r in accuracy + bench)

    fits = fit_slopes(bench)
    slopes = slope_rows(fits)
    common.save_csv("slopes.csv", slopes, data_final=final)
    print(f"\n{'sweep':6s}{'method':12s}{'part':21s}{'slope b':>8s}{'theory':>8s}"
          f"{'R^2':>8s}{'sizes':>6s}  residuals of log t")
    for r in slopes:
        theory = "" if r["theory"] is None else r["theory"]
        print(f"{r['sweep']:6s}{r['method']:12s}{r['part']:21s}{r['slope']:8.2f}"
              f"{theory:>8}{r['r2']:8.3f}{r['sizes']:6d}  {r['residuals']}")
        if r["part"] == "total" and r["sizes"] < 5:
            print("      WARNING: fewer than 5 sizes, so this slope is weak evidence")

    text = comparison(accuracy, bench, fits)
    if not final:
        text = ("**NOT FINAL.** Made with temporary np.linalg stubs or in quick mode. "
                "Draw no conclusions from these timings or slopes.\n\n" + text)
    text += (f"\n\n## Measured on\n\n{env['cpu']}, {env['cores']} cores, "
             f"{env['ram_gb']} GB RAM, {env['os']}, Python {env['python']}, "
             f"BLAS: {'; '.join(env['blas'])}, "
             + ", ".join(f"{k} {v}" for k, v in env["libraries"].items()) + "\n")
    path = out / "comparison_table.md"
    path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"saved {path}")

    plot_scaling(bench, fits, final)
    plot_stages(bench, final)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
