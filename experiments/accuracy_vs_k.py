"""Recognition accuracy against the number of eigenfaces k, for every method,
metric and dataset (owner: C).

Run:  python -m experiments.accuracy_vs_k [--quick]
"""

import sys

import matplotlib.pyplot as plt

from eigenfaces import config, data, interfaces, recognition as rec
from experiments import common

NOT_FINAL = " (NOT FINAL: stubs)" if interfaces.USING_STUBS else ""
METHODS = ("covariance", "svd", "snapshot")
# The curves should lie on top of each other, so each method gets a different
# style: a thick pale line, a dashed line and dots stay visible when they overlap.
STYLE = {"covariance": dict(color=common.BLUE, lw=6, alpha=0.4),
         "svd": dict(color=common.ORANGE, ls="--"),
         "snapshot": dict(color=common.AQUA, ls="none", marker="o")}


def evaluate(faces, seeds, k_values):
    """One row per seed, method, k and metric, with accuracy and the baseline."""
    X, y = faces.X, faces.labels
    rows = []
    for seed in seeds:
        train, test = data.checked_split(faces, seed)
        baseline = data.majority_baseline(y[train], y[test])
        for method, pca_fit in interfaces.pca_methods().items():
            # Fit once at the largest k. Eigenfaces are sorted, so the best k
            # eigenfaces are simply the first k columns.
            mu, W, lam = pca_fit(X[train], max(k_values))
            print(f"  {faces.name} seed {seed}: {method} fitted", flush=True)
            z_train = rec.project(X[train], mu, W)
            z_test = rec.project(X[test], mu, W)
            for k in k_values:
                for metric in config.METRICS:
                    pred = rec.predict_1nn(z_test[:, :k], z_train[:, :k], y[train],
                                           metric, lam[:k])
                    rows.append(dict(
                        dataset=faces.name, seed=seed, method=method, metric=metric,
                        k=k, accuracy=rec.accuracy(y[test], pred),
                        balanced_accuracy=rec.balanced_accuracy(y[test], pred),
                        baseline=baseline))
    return rows


def mean(rows, value, **match):
    """Mean over seeds of `value` in the rows that match, e.g. method="svd"."""
    return common.mean_std(rows, value, **match)[0]


def report(name, rows, k_values):
    """Print mean accuracy for every metric, k and method, and the headline."""
    print(f"\n{name}: mean accuracy over seeds (majority baseline "
          f"{mean(rows, 'baseline'):.1%})")
    print(f"{'metric':10s}{'k':>4s}" + "".join(f"{m:>12s}" for m in METHODS))
    for metric in config.METRICS:
        for k in k_values:
            print(f"{metric:10s}{k:4d}" + "".join(
                f"{mean(rows, 'accuracy', method=m, metric=metric, k=k):12.1%}"
                for m in METHODS))
    print(f"HEADLINE, {name}, snapshot, k = {config.HEADLINE_K} (fixed in advance):")
    for metric in config.METRICS:
        match = dict(method="snapshot", metric=metric, k=config.HEADLINE_K)
        print(f"  {metric:10s} accuracy {mean(rows, 'accuracy', **match):.1%}, "
              f"balanced accuracy {mean(rows, 'balanced_accuracy', **match):.1%}")


def check_overlap(name, rows):
    """All methods compute the same subspace, so their accuracies must match.

    Prints FLAG (a bug) if two methods' mean accuracies differ by more than 0.5%.
    """
    worst = 0.0
    for metric in config.METRICS:
        for k in set(r["k"] for r in rows):
            means = [mean(rows, "accuracy", method=m, metric=metric, k=k)
                     for m in METHODS]
            worst = max(worst, max(means) - min(means))
    overlap = worst <= 0.005
    print(f"{name}: largest gap between methods = {worst:.2%}. "
          + ("Curves overlap." if overlap else "*** FLAG: CURVES DO NOT OVERLAP ***"))
    return overlap


def plot(all_rows, k_values):
    """One row of panels per dataset, one panel per metric, 3 methods in each."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for row, name in zip(axes, ("olivetti", "lfw")):
        rows = [r for r in all_rows if r["dataset"] == name]
        for ax, metric in zip(row, config.METRICS):
            for method in METHODS:
                curve = [mean(rows, "accuracy", method=method, metric=metric, k=k)
                         for k in k_values]
                ax.plot(k_values, curve, label=method, **STYLE[method])
            ax.axhline(mean(rows, "baseline"), color=common.MUTED, ls=":",
                       label="majority baseline")
            ax.set_xscale("log")
            ax.set_xticks(k_values, [str(k) for k in k_values])
            ax.set_ylim(0, 1)
            ax.set_title(f"{name}, {metric}")
        row[0].set_ylabel("accuracy")
    for ax in axes[1]:
        ax.set_xlabel("number of eigenfaces k (log scale)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Accuracy against number of eigenfaces, mean over seeds" + NOT_FINAL)
    fig.tight_layout()
    fig.savefig(common.results_dir() / "accuracy_vs_k.png", dpi=120)
    plt.close(fig)


def main(quick=False):
    common.start(quick)
    seeds = config.QUICK_SEEDS if quick else config.SEEDS
    k_values = config.QUICK_K_VALUES if quick else config.K_VALUES
    all_rows = []
    for faces in common.load_datasets():
        rows = evaluate(faces, seeds, k_values)
        report(faces.name, rows, k_values)
        check_overlap(faces.name, rows)
        all_rows += rows
    common.save_csv("accuracy_vs_k.csv", all_rows)
    plot(all_rows, k_values)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
