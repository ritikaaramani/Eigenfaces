"""How dividing by sigma_i amplifies rounding error in snapshot PCA (owner: C).
Also saves the picture of the mean face and the top eigenfaces.

Run:  python -m experiments.amplification [--quick]
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import config, data, interfaces, snapshot
from eigenfaces.qr import householder_qr
from experiments import common

NOT_FINAL = " (NOT FINAL: stubs)" if interfaces.USING_STUBS else ""


def synthetic_ill_conditioned(n=60, d=500, smallest=1e-7, seed=0):
    """SYNTHETIC matrix (not faces) X = A diag(sigma) B^T, sigma from 1 to `smallest`.

    A and B have orthonormal columns (D's QR). A's columns are orthogonal to
    the all-ones vector, so X's columns already have mean 0 and centring
    does not change sigma. Returns (X, sigma).
    """
    rng = np.random.default_rng(seed)
    r = n - 1
    A, _ = householder_qr(np.hstack([np.ones((n, 1)), rng.standard_normal((n, r))]))
    B, _ = householder_qr(rng.standard_normal((d, r)))
    sigma = np.logspace(0, np.log10(smallest), r)
    X = (A[:, 1:] * sigma) @ B.T        # drop A's first column: the ones direction
    return X, sigma


def component_errors(W):
    """Error of eigenface i = || W[:, :i+1]^T u_i - e_i ||, 0 in exact arithmetic.

    It measures how far u_i is from unit length and from being orthogonal to
    the eigenfaces before it. Cost O(d k^2).
    """
    W = W.astype(np.float64)    # measure in float64, so it adds no error itself
    errors = []
    for i in range(W.shape[1]):
        e_i = np.zeros(i + 1)
        e_i[i] = 1
        r = W[:, :i + 1].T @ W[:, i] - e_i
        errors.append(np.sqrt(np.sum(r * r)))
    return np.array(errors)


def measure():
    """One row per component, for real Olivetti, real LFW and the synthetic X,
    each in float64 and float32. theory = eps * (sigma_1 / sigma_i)^2."""
    cases = []
    for faces in common.load_datasets():
        train, _ = data.checked_split(faces, config.SEEDS[0])
        cases.append((f"REAL faces: {faces.name}", faces.X[train]))
    cases.append(("SYNTHETIC matrix (not faces)", synthetic_ill_conditioned()[0]))

    rows = []
    for name, X in cases:
        for dtype in (np.float64, np.float32):
            _, W, lam = snapshot.pca_fit(X.astype(dtype), len(X) - 1)
            ratio = np.sqrt(lam[0] / lam.astype(np.float64))   # sigma_1 / sigma_i
            errors = component_errors(W)
            eps = np.finfo(dtype).eps
            for i in range(len(errors)):
                rows.append(dict(data=name, dtype=dtype.__name__, component=i + 1,
                                 sigma1_over_sigma=ratio[i], error=errors[i],
                                 theory=eps * ratio[i] ** 2))
    return rows


def plot(rows):
    """Measured error against sigma_1 / sigma_i, next to the theory line."""
    names = ["REAL faces: olivetti", "REAL faces: lfw", "SYNTHETIC matrix (not faces)"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        for dtype, color in (("float64", common.BLUE), ("float32", common.ORANGE)):
            part = [r for r in rows if r["data"] == name and r["dtype"] == dtype]
            x = [r["sigma1_over_sigma"] for r in part]
            ax.plot(x, [r["error"] for r in part], "o", color=color, ms=3,
                    label=f"measured, {dtype}")
            ax.plot(x, [r["theory"] for r in part], "--", color=color, lw=1,
                    label=f"theory eps·(σ₁/σᵢ)², {dtype}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name)
        ax.set_xlabel("σ₁/σᵢ   (trailing components to the right)")
    axes[0].set_ylabel("orthogonality error of eigenface uᵢ")
    axes[0].legend()
    fig.suptitle("Snapshot PCA: dividing by σᵢ amplifies rounding error" + NOT_FINAL)
    fig.tight_layout()
    fig.savefig(common.results_dir() / "amplification.png", dpi=120)
    plt.close(fig)


def plot_eigenfaces():
    """Mean face and the top 16 eigenfaces of Olivetti, with their share of variance."""
    faces = data.load_olivetti()
    train, _ = data.checked_split(faces, config.SEEDS[0])
    mu, W, lam = snapshot.pca_fit(faces.X[train], 16)
    _, Xc = data.center(faces.X[train])
    total = np.sum(Xc * Xc) / (len(train) - 1)    # trace of the covariance
    fig, axes = plt.subplots(3, 6, figsize=(11, 6))
    pictures = [(mu, "mean face")]
    pictures += [(W[:, i], f"#{i + 1}: {lam[i] / total:.1%}") for i in range(16)]
    for ax, (picture, title) in zip(axes.flat, pictures):
        ax.imshow(picture.reshape(faces.native_shape), cmap="gray")
        ax.set_title(title, fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Olivetti: mean face and top 16 eigenfaces" + NOT_FINAL)
    fig.tight_layout()
    fig.savefig(common.results_dir() / "eigenfaces_olivetti.png", dpi=120)
    plt.close(fig)


def main(quick=False):
    common.start(quick)
    rows = measure()
    print(f"\n{'data':30s}{'dtype':9s}{'kept':>5s}{'s1/s_last':>11s}"
          f"{'worst error':>13s}{'theory':>10s}")
    for name in dict.fromkeys(r["data"] for r in rows):     # each case, in order
        for dtype in ("float64", "float32"):
            part = [r for r in rows if r["data"] == name and r["dtype"] == dtype]
            last = part[-1]
            worst = max(r["error"] for r in part)
            print(f"{name:30s}{dtype:9s}{len(part):5d}{last['sigma1_over_sigma']:11.1e}"
                  f"{worst:13.1e}{last['theory']:10.1e}")
    common.save_csv("amplification.csv", rows)
    plot(rows)
    plot_eigenfaces()


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
