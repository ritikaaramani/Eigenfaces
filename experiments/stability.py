"""Numerical stability stress tests: where Method 1 breaks (owner: A).

Run:  python -m experiments.stability [--quick]

Three tests, each run on all three methods with the same inputs:

  1. Condition number sweep. Synthetic data whose singular values go from 1
     down to `smallest`, so kappa(Xc) = 1 / smallest is known exactly. For each
     method: how many components it keeps, and how wrong the kept ones are.
  2. Rank deficiency. Data whose true rank r is smaller than the k requested:
     synthetic data, and real faces where every photo appears twice.
  3. float32 vs float64 on real Olivetti faces.

The question behind all three: Methods 1 and 3 form Xc^T Xc or Xc Xc^T;
Method 2 works on Xc itself. What difference does that make?
"""

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import config, data, interfaces
from eigenfaces.qr import householder_qr
from eigenfaces.shared import FewerComponentsWarning
from experiments import common

METHODS = ("covariance", "svd", "snapshot")
COLORS = {"covariance": common.BLUE, "svd": common.ORANGE, "snapshot": common.AQUA}
DTYPES = (np.float64, np.float32)

# Test 1: the smallest singular value, relative to the largest (which is 1).
SMALLEST = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12)
QUICK_SMALLEST = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
N, D = 60, 500              # synthetic size: n faces of d pixels


# ---------------------------------------------------------------- helpers

def synthetic(sigma, n=N, d=D, seed=0):
    """Synthetic data X (n x d) whose centred singular values are exactly sigma.

    X = A diag(sigma) B^T with orthonormal columns in A and B (D's QR).
    A's columns are perpendicular to the all-ones vector, so every column of X
    already has mean 0: centring changes nothing and sigma stays exact.
    len(sigma) can be at most n - 1. If it is less, X is rank deficient.
    """
    rng = np.random.default_rng(seed)
    r = len(sigma)
    A, _ = householder_qr(np.hstack([np.ones((n, 1)), rng.standard_normal((n, r))]))
    B, _ = householder_qr(rng.standard_normal((d, r)))
    return (A[:, 1:] * sigma) @ B.T     # drop A's first column: the ones direction


def fit(method, X, k):
    """Run one method. Returns (W, lam, warned): warned is True if the method
    said it kept fewer than k components."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FewerComponentsWarning)
        _, W, lam = interfaces.pca_methods()[method](X, k)
    warned = any(issubclass(w.category, FewerComponentsWarning) for w in caught)
    return W, lam.astype(np.float64), warned


def singular_values(lam, n):
    """Turn covariance eigenvalues back into singular values of Xc:
    lam = sigma^2 / (n - 1), so sigma = sqrt(lam (n - 1))."""
    return np.sqrt(np.maximum(lam, 0) * (n - 1))


def worst_relative_error(estimate, truth):
    """Largest |estimate_i / truth_i - 1| over the components both have."""
    m = min(len(estimate), len(truth))
    if m == 0:
        return float("nan")
    return float(np.max(np.abs(estimate[:m] / truth[:m] - 1)))


def subspace_gap(W, W_ref):
    """How far the columns of W are from the subspace spanned by W_ref.

    W - W_ref (W_ref^T W) is the part of W that sticks out of W_ref's subspace;
    its Frobenius norm is sqrt(sum of sin^2 of the principal angles). 0 means
    the same subspace, whatever the signs or order of the columns. Measured
    with sines, not arccos, which is inaccurate for tiny angles.
    """
    W, W_ref = W.astype(np.float64), W_ref.astype(np.float64)
    out = W - W_ref @ (W_ref.T @ W)
    return float(np.sqrt(np.sum(out * out)))


def orthogonality_error(W):
    """|| W^T W - I ||_F, measured in float64: 0 for perfectly orthonormal W."""
    W = W.astype(np.float64)
    E = W.T @ W - np.eye(W.shape[1])
    return float(np.sqrt(np.sum(E * E)))


# ----------------------------------------------------------- the 3 tests

def condition_sweep(smallest_values):
    """Test 1: one row per smallest sigma, dtype and method."""
    rows = []
    for smallest in smallest_values:
        sigma = np.logspace(0, np.log10(smallest), N - 1)   # 1 down to smallest
        X64 = synthetic(sigma)
        for dtype in DTYPES:
            for method in METHODS:
                W, lam, warned = fit(method, X64.astype(dtype), N - 1)
                est = singular_values(lam, N)
                rows.append(dict(
                    test="condition", data="synthetic", dtype=dtype.__name__,
                    method=method, kappa=1 / smallest, true_rank=N - 1,
                    kept=W.shape[1], warned=warned,
                    worst_sigma_error=worst_relative_error(est, sigma),
                    smallest_sigma_error=abs(est[-1] / sigma[len(est) - 1] - 1)
                    if len(est) else float("nan"),
                    orthogonality=orthogonality_error(W)))
                print(f"  condition  kappa {1 / smallest:7.0e}  {dtype.__name__:8s}"
                      f"{method:11s} kept {W.shape[1]:3d}/{N - 1}")
    return rows


def rank_deficiency(faces):
    """Test 2: ask for more components than the data really has."""
    rows = []
    cases = []

    # Synthetic: rank 20, well conditioned (sigma from 1 to 0.01), ask for 40.
    sigma = np.logspace(0, -2, 20)
    cases.append(("synthetic, rank 20", synthetic(sigma), 20, 40, sigma))

    # Real faces: 40 different photos, each one twice. The duplicates add no
    # new direction, so centred rank is 40 - 1 = 39, not 80 - 1 = 79.
    X = faces.X[:40]
    cases.append(("40 faces, each twice", np.vstack([X, X]), 39, 60, None))

    for name, X, true_rank, k, sigma_true in cases:
        if sigma_true is None:
            # Truth for the duplicated faces: Method 2 (float64) on the 40
            # distinct faces. Stacking every centred row twice doubles
            # Xc^T Xc, so every singular value grows by sqrt(2).
            _, lam_ref, _ = fit("svd", X[:40], k)
            sigma_true = singular_values(lam_ref, 40) * np.sqrt(2)
        for method in METHODS:
            W, lam, warned = fit(method, X, k)
            est = singular_values(lam, len(X))
            rows.append(dict(
                test="rank", data=name, dtype="float64", method=method,
                true_rank=true_rank, requested=k, kept=W.shape[1], warned=warned,
                worst_sigma_error=worst_relative_error(est, sigma_true),
                orthogonality=orthogonality_error(W)))
    return rows


def precision(faces):
    """Test 3: each method on real faces in float32 and float64, compared with
    a float64 reference (Method 2, the most accurate path; B validated it
    against np.linalg.svd)."""
    train, _ = data.checked_split(faces, config.SEEDS[0])
    X = faces.X[train]
    k = config.HEADLINE_K
    W_ref, lam_ref, _ = fit("svd", X, k)
    rows = []
    for dtype in DTYPES:
        for method in METHODS:
            W, lam, warned = fit(method, X.astype(dtype), k)
            m = min(W.shape[1], W_ref.shape[1])
            rows.append(dict(
                test="precision", data=f"{faces.name} {faces.images.shape[1]}x"
                                       f"{faces.images.shape[2]}",
                dtype=dtype.__name__, method=method, requested=k, kept=W.shape[1],
                warned=warned, worst_lambda_error=worst_relative_error(lam, lam_ref),
                subspace_gap=subspace_gap(W[:, :m], W_ref[:, :m]), orthogonality=orthogonality_error(W)))
            print(f"  precision  {dtype.__name__:8s}{method:11s} kept {W.shape[1]}")
    return rows


# ------------------------------------------------------- printing, plots

def report(rows):
    print("\nTest 1, condition number sweep (synthetic, n = 60, d = 500, "
          f"{N - 1} true components)")
    print(f"{'kappa':>8s} {'dtype':8s}" + "".join(f"{m:>22s}" for m in METHODS))
    print(f"{'':17s}" + "      kept  worst err" * len(METHODS))
    part = [r for r in rows if r["test"] == "condition"]
    for kappa in dict.fromkeys(r["kappa"] for r in part):
        for dtype in ("float64", "float32"):
            cells = ""
            for method in METHODS:
                r = next(x for x in part if x["kappa"] == kappa
                         and x["dtype"] == dtype and x["method"] == method)
                cells += f"{r['kept']:10d}{r['worst_sigma_error']:11.1e} "
            print(f"{kappa:8.0e} {dtype:8s}{cells}")

    print("\nTest 2, rank deficiency (float64)")
    print(f"{'data':22s}{'method':11s}{'true rank':>10s}{'asked':>7s}{'kept':>6s}"
          f"{'warned':>8s}{'worst err':>11s}")
    for r in (x for x in rows if x["test"] == "rank"):
        print(f"{r['data']:22s}{r['method']:11s}{r['true_rank']:10d}{r['requested']:7d}"
              f"{r['kept']:6d}{str(r['warned']):>8s}{r['worst_sigma_error']:11.1e}")

    print("\nTest 3, float32 vs float64 on real faces (reference: Method 2, float64)")
    print(f"{'data':16s}{'dtype':9s}{'method':11s}{'kept':>5s}{'lambda err':>12s}"
          f"{'subsp gap':>11s}{'||WtW-I||':>11s}")
    for r in (x for x in rows if x["test"] == "precision"):
        print(f"{r['data']:16s}{r['dtype']:9s}{r['method']:11s}{r['kept']:5d}"
              f"{r['worst_lambda_error']:12.1e}{r['subspace_gap']:11.1e}"
              f"{r['orthogonality']:11.1e}")


def plot(rows):
    """Left: components kept against kappa. Middle: worst sigma error against
    kappa. Right: float32 vs float64 error on real faces."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    part = [r for r in rows if r["test"] == "condition"]
    for method in METHODS:
        for dtype, style in (("float64", "o-"), ("float32", "s--")):
            sel = [r for r in part if r["method"] == method and r["dtype"] == dtype]
            kappa = [r["kappa"] for r in sel]
            axes[0].plot(kappa, [r["kept"] for r in sel], style, color=COLORS[method],
                         ms=4, label=f"{method}, {dtype}")
            axes[1].plot(kappa, [r["worst_sigma_error"] for r in sel], style,
                         color=COLORS[method], ms=4)
    axes[0].axhline(N - 1, color=common.MUTED, lw=1, ls=":")
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_xlabel("condition number κ(Xc) = σ₁ / σ_min")
    axes[0].set_ylabel(f"components kept (true: {N - 1}, dotted)")
    axes[0].set_title("Test 1: components kept")
    axes[0].legend(fontsize=7)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("worst relative error of the kept σᵢ")
    axes[1].set_title("Test 1: accuracy of what is kept")

    prec = [r for r in rows if r["test"] == "precision"]
    x = np.arange(len(METHODS))
    # Greys here, so the colours keep meaning "method" in every panel.
    for dtype, shift, color in (("float64", -0.2, common.GRID), ("float32", 0.2, common.MUTED)):
        values = [next(r["worst_lambda_error"] for r in prec
                       if r["method"] == m and r["dtype"] == dtype) for m in METHODS]
        axes[2].bar(x + shift, np.maximum(values, 1e-17), width=0.4, color=color,
                    edgecolor=common.MUTED, label=dtype)
    # Method 2 in float64 IS the reference, so its error is 0 by definition.
    axes[2].text(x[METHODS.index("svd")] - 0.2, 3e-17, "reference", rotation=90,
                 ha="center", va="bottom", fontsize=7, color=common.INK)
    axes[2].set_xticks(x, METHODS)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("worst relative eigenvalue error")
    axes[2].set_title(f"Test 3: real faces, {prec[0]['data']}")
    axes[2].legend()
    common.save_figure(fig, "stability.png", "Numerical stability of the three methods")


def main(quick=False):
    common.start(quick)
    olivetti = data.load_olivetti()
    if quick:                       # smaller images keep Method 1 fast
        olivetti = data.resize_faces(olivetti, (32, 32))
    rows = condition_sweep(QUICK_SMALLEST if quick else SMALLEST)
    rows += rank_deficiency(olivetti)
    rows += precision(olivetti)
    report(rows)
    # The three tests record different columns: give every row all of them,
    # left blank where a test does not measure that column.
    columns = list(dict.fromkeys(key for row in rows for key in row))
    common.save_csv("stability.csv", [{c: row.get(c, "") for c in columns}
                                      for row in rows])
    plot(rows)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
