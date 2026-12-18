"""Recognition accuracy against the number of eigenfaces, for every method,
metric and dataset (owner: C).

Run:  python -m experiments.accuracy_vs_k [--quick]
"""

import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from eigenfaces import config, data, interfaces, recognition as rec
from experiments import common

# Line styles differ as well as colours, because the curves should overlap:
# a thick line underneath stays visible around the thinner ones on top.
STYLE = {
    "covariance": dict(color=common.BLUE, lw=6, alpha=0.45),
    "svd": dict(color=common.ORANGE, lw=2, ls="--"),
    "snapshot": dict(color=common.AQUA, lw=0, marker="o", ms=6, mec="white"),
}
OVERLAP_LIMIT = 0.005       # flag methods whose mean accuracies differ by more


def evaluate(faces, seeds=config.SEEDS, k_values=config.K_VALUES):
    """Return (rows, predictions): a row per seed, method, metric and k."""
    X, y = faces.X, faces.labels
    rows, predictions = [], {}
    for seed in seeds:
        train, test = data.checked_split(faces, seed)
        baseline = data.majority_baseline(y[train], y[test])
        for method, pca_fit in interfaces.pca_methods().items():
            start = perf_counter()
            mu, W, lam = pca_fit(X[train], max(k_values))
            print(f"  {faces.name} seed {seed} {method}: fitted in "
                  f"{perf_counter() - start:.1f}s", flush=True)
            gallery, query = rec.project(X[train], mu, W), rec.project(X[test], mu, W)
            for k in k_values:
                # Eigenfaces are sorted, so the best k are the first k columns
                # and one fit serves every k. If components were dropped, r < k.
                r = min(k, W.shape[1])
                for metric in config.METRICS:
                    pred = rec.predict_1nn(query[:, :r], gallery[:, :r], y[train],
                                           metric, lam[:r])
                    predictions[seed, method, metric, k] = pred
                    rows.append(dict(
                        dataset=faces.name, seed=seed, method=method, metric=metric,
                        k=k, components=r, accuracy=rec.accuracy(y[test], pred),
                        balanced_accuracy=rec.balanced_accuracy(y[test], pred),
                        baseline=baseline))
    return rows, predictions


def report(faces, rows):
    """Print mean +/- std over seeds, always with the majority baseline."""
    methods = list(STYLE)
    lfw = faces.name == "lfw"
    print(f"\n{faces.name}: accuracy, mean +/- std over "
          f"{len({r['seed'] for r in rows})} seeds")
    print(f"{'metric':10s}{'k':>4s}" + "".join(f"{m:>16s}" for m in methods)
          + f"{'baseline':>10s}" + ("   balanced (snapshot)" if lfw else ""))
    for metric in config.METRICS:
        for k in sorted({r["k"] for r in rows}):
            line = f"{metric:10s}{k:4d}"
            for m in methods:
                a, s = common.mean_std(rows, "accuracy", method=m, metric=metric, k=k)
                line += f"{a:9.1%} +/-{s:4.1%}"
            line += f"{common.mean_std(rows, 'baseline')[0]:10.1%}"
            if lfw:
                b, s = common.mean_std(rows, "balanced_accuracy", method="snapshot",
                                       metric=metric, k=k)
                line += f"{b:12.1%} +/-{s:4.1%}"
            print(line)
    if lfw:
        print(f"(always guessing one person gives a balanced accuracy of "
              f"{1 / len(faces.people):.1%})")


def headline(name, rows):
    """The numbers to quote: always at HEADLINE_K. Best k is only a trend."""
    print(f"\nHEADLINE, {name}, k = {config.HEADLINE_K} (fixed in advance), snapshot:")
    for metric in config.METRICS:
        match = dict(method="snapshot", metric=metric)
        a, s = common.mean_std(rows, "accuracy", k=config.HEADLINE_K, **match)
        line = (f"  {metric:10s}{a:6.1%} +/- {s:.1%}   majority baseline "
                f"{common.mean_std(rows, 'baseline')[0]:.1%}")
        if name == "lfw":
            b = common.mean_std(rows, "balanced_accuracy", k=config.HEADLINE_K, **match)
            line += f"   balanced {b[0]:.1%} +/- {b[1]:.1%}"
        means = {k: common.mean_std(rows, "accuracy", k=k, **match)[0]
                 for k in sorted({r["k"] for r in rows})}
        peak = max(means, key=means.get)
        print(line + f"   [trend: highest at k = {peak}]")
    print("  The trend was read off TEST accuracy, not tuned on separate data, so "
          "don't quote it as a result.")


def check_overlap(name, rows, predictions):
    """All methods compute the same subspace, so their accuracies should match."""
    methods = sorted({r["method"] for r in rows})
    worst = 0.0
    for metric in config.METRICS:
        for k in {r["k"] for r in rows}:
            means = [common.mean_std(rows, "accuracy", method=m, metric=metric, k=k)[0]
                     for m in methods]
            worst = max(worst, max(means) - min(means))
    different = total = 0
    for (seed, method, metric, k), pred in predictions.items():
        if method != "snapshot":
            different += int(np.sum(pred != predictions[seed, "snapshot", metric, k]))
            total += len(pred)
    overlap = worst <= OVERLAP_LIMIT
    print(f"\n{name}: largest gap in mean accuracy between methods = {worst:.2%}. "
          + ("Curves overlap." if overlap else "*** FLAG: CURVES DO NOT OVERLAP ***"))
    print(f"  {different} of {total} predictions differ from the snapshot method's")
    if interfaces.stubs_in_use():
        print("  This PROVES NOTHING yet: the stubs are np.linalg, not the "
              "team's own code.")
    return overlap


def plot(results):
    """results maps a dataset name to (faces, rows)."""
    panels = [("olivetti", "accuracy", "Olivetti accuracy"),
              ("lfw", "accuracy", "LFW accuracy"),
              ("lfw", "balanced_accuracy", "LFW balanced accuracy")]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
    for row, (name, value, label) in zip(axes, panels):
        faces, rows = results[name]
        ks = sorted({r["k"] for r in rows})
        for ax, metric in zip(row, config.METRICS):
            for method, style in STYLE.items():
                stats = [common.mean_std(rows, value, method=method, metric=metric, k=k)
                         for k in ks]
                mean, std = np.array(stats).T
                ax.plot(ks, mean, label=method, **style)
            ax.fill_between(ks, mean - std, mean + std, color=common.AQUA,
                            alpha=0.15, lw=0, label="snapshot ±1 std")
            common.draw_baseline(ax, f"{label}, {metric}", value, rows,
                                 len(faces.people))
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20, 50, 150], [1, 2, 5, 10, 20, 50, 150])
            ax.minorticks_off()
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        row[0].set_ylabel(value.replace("_", " "))
    for ax in axes[-1]:
        ax.set_xlabel("number of eigenfaces k (log scale)")
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 0.08))
    n_seeds = len({r["seed"] for r in rows})
    title = f"Accuracy against number of eigenfaces, mean over {n_seeds} seeds"
    if interfaces.stubs_in_use():
        title += "\nOverlapping curves prove nothing until the stubs are replaced"
    common.save_figure(fig, "accuracy_vs_k.png", title)


def main(quick=False):
    common.start(quick)
    seeds = config.QUICK_SEEDS if quick else config.SEEDS
    k_values = config.QUICK_K_VALUES if quick else config.K_VALUES
    results, overlaps = {}, []
    for faces in common.load_datasets():
        rows, predictions = evaluate(faces, seeds, k_values)
        results[faces.name] = faces, rows
        report(faces, rows)
        headline(faces.name, rows)
        overlaps.append(check_overlap(faces.name, rows, predictions))
    common.save_csv("accuracy_vs_k.csv", [r for _, rows in results.values() for r in rows])
    plot(results)
    return all(overlaps)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
