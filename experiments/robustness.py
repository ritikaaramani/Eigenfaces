"""How accuracy falls when TEST images are damaged; training images stay clean
(owner: C).

Run:  python -m experiments.robustness [--quick]

Only the snapshot method is used: the question here is which distance metric
copes best in the face space, and all three methods compute the same face space.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from eigenfaces import config, data, recognition as rec, snapshot
from experiments import common

# Severity 0 is always the undamaged image, as a reference.
SEVERITIES = {
    "noise": (0, 0.05, 0.1, 0.2, 0.3, 0.4),
    "occlusion": (0, 0.05, 0.1, 0.2, 0.3, 0.4),
    "lighting": (0, 0.2, 0.4, 0.6, 0.8, 1.0),
}
AXIS_LABEL = {"noise": "noise standard deviation (pixels are 0 to 1)",
              "occlusion": "fraction of the image covered",
              "lighting": "strength of the side light"}
COLORS = dict(zip(config.METRICS, (common.BLUE, common.ORANGE, common.AQUA)))
MARKERS = dict(zip(config.METRICS, "os^"))


def corrupt(images, kind, severity, seed):
    """Return damaged copies of images (n, h, w), still within [0, 1].

    The same seed gives the same random pattern at every severity, so only the
    strength changes along each curve.
    """
    rng = np.random.default_rng(seed)
    n, h, w = images.shape
    if severity == 0:
        return images.copy()

    if kind == "noise":
        return np.clip(images + severity * rng.standard_normal(images.shape), 0, 1)

    if kind == "occlusion":
        # One black rectangle per image, with the image's own proportions. Each
        # side is sqrt(severity) of the full side, so the area is `severity`.
        bh, bw = round(h * np.sqrt(severity)), round(w * np.sqrt(severity))
        out = images.copy()
        for image, (a, b) in zip(out, rng.random((n, 2))):
            top, left = int(a * (h - bh + 1)), int(b * (w - bw + 1))
            image[top:top + bh, left:left + bw] = 0
        return out

    if kind == "lighting":
        # Light from the left or right: multiply by a ramp from 1 - severity on
        # the dark side to 1 + severity on the bright side.
        ramp = np.linspace(-1, 1, w)[None, None, :]
        side = rng.choice([-1, 1], size=(n, 1, 1))
        return np.clip(images * (1 + severity * side * ramp), 0, 1)

    raise ValueError(f"unknown corruption {kind!r}")


def evaluate(faces, seeds=config.SEEDS, k=config.HEADLINE_K):
    X, y = faces.X, faces.labels
    rows = []
    for seed in seeds:
        train, test = data.checked_split(faces, seed)
        baseline = data.majority_baseline(y[train], y[test])
        mu, W, lam = snapshot.pca_fit(X[train], k)      # clean images only
        gallery = rec.project(X[train], mu, W)
        for kind, severities in SEVERITIES.items():
            for severity in severities:
                damaged = corrupt(faces.images[test], kind, severity, seed)
                query = rec.project(damaged.reshape(len(test), -1), mu, W)
                for metric in config.METRICS:
                    pred = rec.predict_1nn(query, gallery, y[train], metric, lam)
                    rows.append(dict(
                        dataset=faces.name, seed=seed, corruption=kind,
                        severity=severity, metric=metric, components=W.shape[1],
                        accuracy=rec.accuracy(y[test], pred),
                        balanced_accuracy=rec.balanced_accuracy(y[test], pred),
                        baseline=baseline))
    return rows


def report(name, rows):
    lfw = name == "lfw"
    print(f"\n{name}: mean accuracy on damaged test images, snapshot, "
          f"k={config.HEADLINE_K}" + (" (balanced accuracy in brackets)" if lfw else ""))
    print(f"{'corruption':11s}{'severity':>8s}"
          + "".join(f"{m:>16s}" for m in config.METRICS) + f"{'baseline':>10s}")
    for kind, severities in SEVERITIES.items():
        for severity in severities:
            line = f"{kind:11s}{severity:8.2f}"
            for metric in config.METRICS:
                match = dict(corruption=kind, severity=severity, metric=metric)
                cell = f"{common.mean_std(rows, 'accuracy', **match)[0]:.1%}"
                if lfw:
                    cell += f" ({common.mean_std(rows, 'balanced_accuracy', **match)[0]:.1%})"
                line += f"{cell:>16s}"
            print(line + f"{common.mean_std(rows, 'baseline')[0]:10.1%}")


def plot(results):
    """results maps a dataset name to (faces, rows)."""
    panels = [("olivetti", "accuracy", "Olivetti accuracy"),
              ("lfw", "accuracy", "LFW accuracy"),
              ("lfw", "balanced_accuracy", "LFW balanced accuracy")]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharey=True, sharex="col")
    for row, (name, value, label) in zip(axes, panels):
        faces, rows = results[name]
        for ax, (kind, severities) in zip(row, SEVERITIES.items()):
            for metric in config.METRICS:
                stats = [common.mean_std(rows, value, corruption=kind,
                                         severity=s, metric=metric) for s in severities]
                mean, std = np.array(stats).T
                ax.plot(severities, mean, color=COLORS[metric], marker=MARKERS[metric],
                        ms=7, mec="white", label=metric)
                ax.fill_between(severities, mean - std, mean + std,
                                color=COLORS[metric], alpha=0.12, lw=0)
            common.draw_baseline(ax, f"{label}, {kind}", value, rows,
                                 len(faces.people))
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        row[0].set_ylabel(value.replace("_", " "))
    for ax, kind in zip(axes[-1], SEVERITIES):
        ax.set_xlabel(AXIS_LABEL[kind])
    axes[0, 2].legend(loc="lower left", bbox_to_anchor=(0, 0.08))
    n_seeds = len({r["seed"] for r in rows})
    common.save_figure(fig, "robustness.png",
                       f"Accuracy on damaged test images, snapshot PCA, "
                       f"k={config.HEADLINE_K}, mean ±1 std over {n_seeds} seeds")


def plot_examples(faces):
    """One face at every severity, to check the damage by eye."""
    fig, axes = plt.subplots(3, 6, figsize=(10, 6))
    for row, (kind, severities) in zip(axes, SEVERITIES.items()):
        for ax, severity in zip(row, severities):
            ax.imshow(corrupt(faces.images[:1], kind, severity, seed=0)[0],
                      cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{kind} {severity}")
            ax.axis("off")
    common.save_figure(fig, "corruption_examples.png", "Test image damage, by severity")


def main(quick=False):
    common.start(quick)
    seeds = config.QUICK_SEEDS if quick else config.SEEDS
    results = {}
    for faces in common.load_datasets():
        rows = evaluate(faces, seeds)
        results[faces.name] = faces, rows
        report(faces.name, rows)
    common.save_csv("robustness.csv", [r for _, rows in results.values() for r in rows])
    plot(results)
    plot_examples(results["olivetti"][0])


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
