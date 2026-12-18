"""How accuracy falls when TEST images are damaged; training images stay clean
(owner: C).

Run:  python -m experiments.robustness [--quick]

Only Method 3 (snapshot) is used: all three methods give the same face space,
and the question here is which distance metric copes best with damage.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import config, data, interfaces, recognition as rec, snapshot
from experiments import common

NOT_FINAL = " (NOT FINAL: stubs)" if interfaces.USING_STUBS else ""
# Severity 0 is the undamaged image, as a reference.
SEVERITIES = {"noise": (0, 0.05, 0.1, 0.2, 0.3, 0.4),          # noise std
              "occlusion": (0, 0.05, 0.1, 0.2, 0.3, 0.4),      # fraction covered
              "lighting": (0, 0.2, 0.4, 0.6, 0.8, 1.0)}        # side-light strength
COLORS = {"euclidean": common.BLUE, "cosine": common.ORANGE, "whitened": common.AQUA}


def add_noise(images, sigma, rng):
    """Add Gaussian noise with standard deviation sigma, keep pixels in [0, 1]."""
    noisy = images + sigma * rng.standard_normal(images.shape)
    return np.clip(noisy, 0, 1)


def add_occlusion(images, fraction, rng):
    """Cover `fraction` of each image with one black rectangle at a random place.

    Each side is sqrt(fraction) of the image's side, so the area is `fraction`.
    """
    n, h, w = images.shape
    box_h, box_w = round(h * np.sqrt(fraction)), round(w * np.sqrt(fraction))
    out = images.copy()
    corners = rng.random((n, 2))                # random top-left corners
    for i in range(n):
        top = int(corners[i, 0] * (h - box_h + 1))
        left = int(corners[i, 1] * (w - box_w + 1))
        out[i, top:top + box_h, left:left + box_w] = 0
    return out


def change_lighting(images, strength, rng):
    """Light from the left or right: multiply by a ramp from 1 - strength on the
    dark side to 1 + strength on the bright side, keep pixels in [0, 1]."""
    n, h, w = images.shape
    ramp = np.linspace(-1, 1, w)                    # left edge -1, right edge +1
    side = rng.choice([-1, 1], size=(n, 1, 1))      # light from left or right
    return np.clip(images * (1 + strength * side * ramp), 0, 1)


def corrupt(images, kind, severity, seed):
    """Damaged copies of images (n x h x w). The same seed gives the same random
    pattern at every severity, so only the strength changes along a curve."""
    rng = np.random.default_rng(seed)
    if severity == 0:
        return images.copy()
    if kind == "noise":
        return add_noise(images, severity, rng)
    if kind == "occlusion":
        return add_occlusion(images, severity, rng)
    return change_lighting(images, severity, rng)


def evaluate(faces, seeds):
    """One row per seed, damage kind, severity and metric, at k = HEADLINE_K."""
    y = faces.labels
    rows = []
    for seed in seeds:
        train, test = data.checked_split(faces, seed)
        mu, W, lam = snapshot.pca_fit(faces.X[train], config.HEADLINE_K)  # clean
        z_train = rec.project(faces.X[train], mu, W)
        for kind in SEVERITIES:
            for severity in SEVERITIES[kind]:
                damaged = corrupt(faces.images[test], kind, severity, seed)
                z_test = rec.project(damaged.reshape(len(test), -1), mu, W)
                for metric in config.METRICS:
                    pred = rec.predict_1nn(z_test, z_train, y[train], metric, lam)
                    rows.append(dict(
                        dataset=faces.name, seed=seed, corruption=kind,
                        severity=severity, metric=metric,
                        accuracy=rec.accuracy(y[test], pred),
                        balanced_accuracy=rec.balanced_accuracy(y[test], pred)))
    return rows


def report(name, rows):
    """Print mean accuracy for every kind of damage, severity and metric."""
    print(f"\n{name}: mean accuracy on damaged test images, k = {config.HEADLINE_K}")
    print(f"{'damage':10s}{'severity':>9s}" + "".join(f"{m:>11s}" for m in config.METRICS))
    for kind in SEVERITIES:
        for severity in SEVERITIES[kind]:
            print(f"{kind:10s}{severity:9.2f}" + "".join(
                f"{common.mean_std(rows, 'accuracy', corruption=kind, severity=severity, metric=m)[0]:11.1%}"
                for m in config.METRICS))


def plot(all_rows):
    """One row of panels per dataset, one panel per kind of damage."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for row, name in zip(axes, ("olivetti", "lfw")):
        rows = [r for r in all_rows if r["dataset"] == name]
        for ax, kind in zip(row, SEVERITIES):
            for metric in config.METRICS:
                curve = [common.mean_std(rows, "accuracy", corruption=kind,
                                         severity=s, metric=metric)[0]
                         for s in SEVERITIES[kind]]
                ax.plot(SEVERITIES[kind], curve, "o-", color=COLORS[metric], label=metric)
            ax.set_ylim(0, 1)
            ax.set_title(f"{name}, {kind}")
            ax.set_xlabel("severity")
        row[0].set_ylabel("accuracy")
    axes[0, 2].legend()
    fig.suptitle(f"Accuracy on damaged test images, snapshot PCA, "
                 f"k = {config.HEADLINE_K}" + NOT_FINAL)
    fig.tight_layout()
    fig.savefig(common.results_dir() / "robustness.png", dpi=120)
    plt.close(fig)


def plot_examples(faces):
    """One face at every severity of every kind of damage, to check it by eye."""
    fig, axes = plt.subplots(3, 6, figsize=(10, 6))
    for row, kind in zip(axes, SEVERITIES):
        for ax, severity in zip(row, SEVERITIES[kind]):
            damaged = corrupt(faces.images[:1], kind, severity, seed=0)[0]
            ax.imshow(damaged, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{kind} {severity}")
            ax.axis("off")
    fig.suptitle("Test image damage, by severity")
    fig.tight_layout()
    fig.savefig(common.results_dir() / "corruption_examples.png", dpi=120)
    plt.close(fig)


def main(quick=False):
    common.start(quick)
    seeds = config.QUICK_SEEDS if quick else config.SEEDS
    all_rows = []
    for faces in common.load_datasets():
        rows = evaluate(faces, seeds)
        report(faces.name, rows)
        all_rows += rows
    common.save_csv("robustness.csv", all_rows)
    plot(all_rows)
    plot_examples(data.load_olivetti())


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
