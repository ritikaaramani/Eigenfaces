"""Comparison table, slopes and log-log plots, made only from saved results (owner: D).

Run:  python -m experiments.make_table [--quick]
Needs accuracy_vs_k.csv, benchmark.csv and environment.json to exist already.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import config
from eigenfaces.lsfit import fit_loglog
from experiments import common

METHODS = ("covariance", "svd", "snapshot")
NAMES = {"covariance": "1 Covariance", "svd": "2 Direct SVD", "snapshot": "3 Snapshot"}
COLORS = {"covariance": common.BLUE, "svd": common.ORANGE, "snapshot": common.AQUA}
# Big-O exponent of d (n fixed) and of n (d fixed): Method 1 forms d x d C, O(n d^2);
# Methods 2 and 3 work with n x d X or n x n G, O(n^2 d).
THEORY = {("d", "covariance"): 2, ("d", "svd"): 1, ("d", "snapshot"): 1,
          ("n", "covariance"): 1, ("n", "svd"): 2, ("n", "snapshot"): 2}
# Written cost of each method: (time, memory), from the architecture PDF.
BIG_O = {
    "covariance": ("O(nd²) + O(d²k) per iteration", "O(d²)"),
    "svd": ("O(n²d) per sweep", "O(nd + n²)"),
    "snapshot": ("O(n²d) + O(n²k) per iteration", "O(n² + nd)"),
}


def ok_rows(bench, sweep, method):
    """Benchmark rows of one sweep and method that actually ran."""
    return [r for r in bench if r["sweep"] == sweep and r["method"] == method
            and r["status"] == "ok"]


def fit_slopes(bench):
    """Slope of log time against log size for each sweep, method and part.
    "total" is compared with THEORY; "form" and "solve" explain any difference."""
    slopes = []
    for sweep in ("d", "n"):
        for method in METHODS:
            rows = ok_rows(bench, sweep, method)
            for part, column in (("total", "seconds"), ("form", "form_seconds"),
                                 ("solve", "solve_seconds")):
                times = [r[column] for r in rows]
                if len(rows) < 2 or not all(times):     # Method 2 has no "form"
                    continue
                slope, intercept, residuals, r2 = fit_loglog([r[sweep] for r in rows], times)
                slopes.append(dict(sweep=sweep, method=method, part=part, slope=slope,
                                   theory=THEORY[sweep, method] if part == "total" else "",
                                   intercept=intercept, r2=r2, sizes=len(rows)))
    return slopes


def accuracy(rows, dataset, method, metric, column="accuracy"):
    """Mean +- standard deviation over seeds at the headline k = 50."""
    mean, std = common.mean_std(rows, column, dataset=dataset, method=method,
                                metric=metric, k=config.HEADLINE_K)
    return f"{mean:.1%} ± {std:.1%}"


def table(header, rows):
    """A markdown table from a header and rows of strings."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def main_rows(acc, slopes, ref):
    """One row per method: accuracy at k = 50, time and memory of the `ref` rows
    with their big-O, and the measured against the theoretical slope."""
    total = {(s["sweep"], s["method"]): s for s in slopes if s["part"] == "total"}
    rows = []
    for m in METHODS:
        slope = [f"{total[s, m]['slope']:.2f} / {THEORY[s, m]}" if (s, m) in total
                 else "too few sizes" for s in ("d", "n")]
        rows.append([NAMES[m], accuracy(acc, "olivetti", m, "euclidean"),
                     accuracy(acc, "lfw", m, "euclidean"), f"{ref[m]['seconds']:.4f} s",
                     BIG_O[m][0], f"{ref[m]['peak_mb']:.1f} MB", BIG_O[m][1], *slope])
    return rows


def detail_rows(acc):
    """Accuracy for every dataset, metric and method, with the majority baseline;
    balanced accuracy only for LFW, where one person has 41% of the images."""
    rows = []
    for name in ("olivetti", "lfw"):
        base = f"{common.mean_std(acc, 'baseline', dataset=name)[0]:.1%}"
        for metric in config.METRICS:
            for m in METHODS:
                balanced = accuracy(acc, name, m, metric, "balanced_accuracy")
                rows.append([name, metric, NAMES[m], accuracy(acc, name, m, metric),
                             base, balanced if name == "lfw" else "-"])
    return rows


def comparison(acc, bench, slopes):
    """The whole report as markdown. Time and memory are compared at the largest d
    that every method could run."""
    d_ref = max(set.intersection(*[{r["d"] for r in ok_rows(bench, "d", m)}
                                   for m in METHODS]))
    ref = {r["method"]: r for r in bench if r["sweep"] == "d" and r["d"] == d_ref}
    skipped = [f"- {NAMES[r['method']]}, n = {r['n']:.0f}, d = {r['d']:.0f}: {r['reason']}"
               for r in bench if r["status"] == "skipped"]
    return "\n\n".join([
        "## Comparison of the three methods",
        table(["Method", "Olivetti accuracy", "LFW accuracy", "Time", "Time big-O",
               "Peak memory", "Memory big-O", "Slope vs d: measured / theory",
               "Slope vs n: measured / theory"],
              main_rows(acc, slopes, ref)),
        f"Accuracy: k = {config.HEADLINE_K}, Euclidean 1-NN, mean ± std over seeds. "
        f"Time and memory: n = {ref['svd']['n']:.0f}, d = {d_ref:.0f}. "
        "Memory is what the method allocates beyond X.",
        f"## Accuracy at k = {config.HEADLINE_K}, all metrics",
        table(["Dataset", "Metric", "Method", "Accuracy", "Majority baseline",
               "Balanced accuracy"], detail_rows(acc)),
        "## Sizes that were skipped", "\n".join(skipped) or "None."])


def size_ticks(ax, sizes):
    """Label the log x axis with the sizes actually measured, as plain numbers."""
    sizes = sorted(set(sizes))
    ax.set_xticks(sizes, [f"{s:.0f}" for s in sizes])
    ax.minorticks_off()


def plot_scaling(bench, slopes, final):
    """Log-log time against d and against n: dots measured, lines fitted."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, sweep in zip(axes, ("d", "n")):
        for s in slopes:
            if s["sweep"] == sweep and s["part"] == "total":
                rows = ok_rows(bench, sweep, s["method"])
                sizes = np.array([r[sweep] for r in rows])
                ax.plot(sizes, [r["seconds"] for r in rows], "o", ms=7,
                        color=COLORS[s["method"]])
                ax.plot(sizes, np.exp(s["intercept"]) * sizes ** s["slope"],
                        color=COLORS[s["method"]], label=f"{NAMES[s['method']]}: slope "
                        f"{s['slope']:.2f}, theory {s['theory']}")
        ax.set(xscale="log", yscale="log", ylabel="median time (s)",
               xlabel="pixels per image d" if sweep == "d" else "training images n",
               title=f"Time against {sweep} (dots: measured, lines: fit)")
        size_ticks(ax, [r[sweep] for r in bench if r["sweep"] == sweep])
        ax.legend()
    common.save_figure(fig, "scaling.png", "How time grows", data_final=final)


def plot_stages(bench, final):
    """Time to form the matrix (C or G) and to solve it, for Methods 1 and 3."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row, method in zip(axes, ("covariance", "snapshot")):
        for ax, sweep in zip(row, ("d", "n")):
            rows = ok_rows(bench, sweep, method)
            sizes = [r[sweep] for r in rows]
            ax.plot(sizes, [r["form_seconds"] for r in rows], "o-", color=common.BLUE,
                    label="form " + ("C (d x d)" if method == "covariance" else "G (n x n)"))
            ax.plot(sizes, [r["solve_seconds"] for r in rows], "s-",
                    color=common.ORANGE, label="eigensolver")
            ax.set(xscale="log", yscale="log", xlabel=sweep, ylabel="median time (s)",
                   title=f"{NAMES[method]}, against {sweep}")
            size_ticks(ax, sizes)
            ax.legend()
    common.save_figure(fig, "stages.png", "Where Methods 1 and 3 spend their time",
                       data_final=final)


def main(quick=False):
    common.start(quick)
    out = common.results_dir()
    acc = common.load_csv("accuracy_vs_k.csv")
    bench = common.load_csv("benchmark.csv")
    env = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    # Final only if the code is final AND the saved numbers were made by final code.
    final = common.is_final() and all(r["final"] for r in acc + bench)
    slopes = fit_slopes(bench)
    common.save_csv("slopes.csv", slopes, data_final=final)
    text = comparison(acc, bench, slopes)
    if not final:
        text = "**NOT FINAL.** Made with temporary stubs or in quick mode.\n\n" + text
    text += "\n\n## Settings\n\n" + config.REDUCED_SETTINGS + "."
    text += "\n\n## Measured on\n\n" + ", ".join(f"{k}: {v}" for k, v in env.items())
    (out / "comparison_table.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    plot_scaling(bench, slopes, final)
    plot_stages(bench, final)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
