"""How dividing by sigma_i amplifies rounding error in snapshot PCA (owner: C).

Run:  python -m experiments.amplification [--quick]
"""

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import config, data, interfaces, snapshot
from experiments import common

COLORS = {"float64": common.BLUE, "float32": common.ORANGE}


def component_errors(W):
    """Error of component i = || (u_1 ... u_i)^T u_i - e_i ||.

    This is how far u_i is from having unit length and being orthogonal to the
    components before it. In exact arithmetic it is 0.

    u_i . u_j = v_i^T G v_j / (sigma_i sigma_j), and G has rounding error of about
    eps * sigma_1^2. So the error can grow up to about eps * (sigma_1/sigma_i)^2:
    one factor 1/sigma_i comes from u_i and, when j is close to i, another comes
    from u_j.
    """
    W = W.astype(np.float64)        # so the measurement adds no float32 error
    E = np.triu(W.T @ W - np.eye(W.shape[1]))
    return np.sqrt(np.sum(E * E, axis=0))


def measure():
    sets = []
    for faces in common.load_datasets():
        train, _ = data.checked_split(faces, config.SEEDS[0])
        sets.append((f"REAL faces: {faces.name}", faces.X[train]))
    sets.append(("SYNTHETIC matrix (not faces)", snapshot.synthetic_ill_conditioned()[0]))

    rows = []
    for name, X in sets:
        for dtype in (np.float64, np.float32):
            _, W, lam = snapshot.pca_fit(X.astype(dtype), len(X) - 1)
            ratios = np.sqrt(lam[0] / lam.astype(np.float64))
            for i, (ratio, error) in enumerate(zip(ratios, component_errors(W)), 1):
                rows.append(dict(data=name, dtype=dtype.__name__, component=i,
                                 sigma1_over_sigma=float(ratio), error=float(error),
                                 theory=float(np.finfo(dtype).eps * ratio ** 2)))
    return rows


def plot(rows):
    names = list(dict.fromkeys(r["data"] for r in rows))
    # Shared axes, so the panels can be compared directly.
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        for dtype, color in COLORS.items():
            part = [r for r in rows if r["data"] == name and r["dtype"] == dtype]
            x = [r["sigma1_over_sigma"] for r in part]
            ax.plot(x, [r["error"] for r in part], color=color, lw=0, marker="o",
                    ms=4, mew=0, label=f"measured, {dtype}")
            ax.plot(x, [r["theory"] for r in part], color=common.MUTED, lw=1.5,
                    ls=(0, (6, 4)),
                    label="expected scale: eps·(σ₁/σᵢ)²" if dtype == "float32" else None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("σ₁/σᵢ   (trailing components to the right)")
    axes[0].set_ylabel("orthogonality error of eigenface uᵢ")
    axes[0].legend(loc="upper right")
    common.save_figure(fig, "amplification.png",
                       "Snapshot PCA: dividing by σᵢ amplifies rounding error")


def main(quick=False):
    common.start(quick)
    # float32 on the synthetic matrix is meant to lose components; the number
    # kept is printed below instead.
    warnings.simplefilter("ignore", interfaces.FewerComponentsWarning)
    rows = measure()
    print("\nOrthogonality error of single components")
    print(f"{'data':30s}{'dtype':9s}{'kept':>5s}{'s1/s_last':>11s}{'first':>10s}"
          f"{'last':>10s}{'largest':>10s}")
    for name in dict.fromkeys(r["data"] for r in rows):
        for dtype in COLORS:
            part = [r for r in rows if r["data"] == name and r["dtype"] == dtype]
            print(f"{name:30s}{dtype:9s}{len(part):5d}"
                  f"{part[-1]['sigma1_over_sigma']:11.1e}{part[0]['error']:10.1e}"
                  f"{part[-1]['error']:10.1e}{max(r['error'] for r in part):10.1e}")
    common.save_csv("amplification.csv", rows)
    plot(rows)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
