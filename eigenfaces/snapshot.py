"""Method 3: snapshot PCA, also called the Gram matrix trick (owner: C).

Run `python -m eigenfaces.snapshot` to measure orthogonality and save the
eigenfaces picture.
"""

import warnings

import numpy as np

from . import config, interfaces
from .data import center
from .shared import record_iterations, stage, warn_if_fewer


def gram_matrix(Xc):
    """G = Xc Xc^T, n x n: inner products between faces. Cost O(n^2 d)."""
    return Xc @ Xc.T


def back_project(Xc, V, sigma):
    """u_i = Xc^T v_i / sigma_i, as the columns of a d x k matrix. Cost O(ndk).

    In exact arithmetic these are already orthonormal:
        u_i . u_j = v_i^T G v_j / (sigma_i sigma_j) = 1 if i = j, else 0.
    """
    return (Xc.T @ V) / sigma


def pca_fit(X, k):
    """PCA of the rows of X (n x d). Returns (mu, W, lam), with W d x r, r <= k.

    Why it works: if G v = sigma^2 v, multiply on the left by Xc^T:
        (Xc^T Xc)(Xc^T v) = sigma^2 (Xc^T v),
    so Xc^T v is an eigenvector of the big d x d matrix with the SAME
    eigenvalue, found from an n x n problem. Its length is
    ||Xc^T v|| = sqrt(v^T G v) = sigma, hence the division by sigma.

    W is deliberately NOT re-orthonormalised. G carries a rounding error of
    about eps * sigma_1^2, which the division turns into an error of about
        eps * sigma_1^2 / (sigma_i sigma_j)     in u_i . u_j.
    The loss of orthogonality in trailing components is something we measure.
    """
    X = np.asarray(X)
    if not np.issubdtype(X.dtype, np.floating):
        X = X.astype(np.float64)
    n, d = X.shape
    if n < 2 or k < 1:
        raise ValueError("need at least 2 faces and k >= 1")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinity")

    mu, Xc = center(X)
    with stage("form"):
        G = gram_matrix(Xc)

    # Centred data has rank at most min(n - 1, d), so asking the solver for more
    # would only return noise. Those pairs have lam = 0, where A's stopping rule
    # ||Gv - lam v|| / |lam| could never be met.
    k_solve = min(k, n - 1, d)
    with stage("solve"):
        vals, V, n_iter, residuals = interfaces.top_k_eigh(
            G, k_solve, config.TOL, config.MAX_ITER)
    record_iterations(n_iter)

    # G is positive semi-definite, so a negative eigenvalue is rounding error.
    sigma = np.sqrt(np.maximum(vals, 0))

    # Eigenvalues of G are sigma^2, with error about eps * sigma_1^2. A sigma_i
    # below sqrt(eps) * sigma_1 is therefore buried in rounding error: forming G
    # squared the condition number. Dividing by it would give noise or NaN.
    eps = np.finfo(X.dtype).eps
    keep = sigma > np.sqrt(eps) * sigma[0]
    warn_if_fewer(int(np.sum(keep)), k)
    limits = config.residual_limits(vals, config.TOL, X.dtype)
    if np.any(residuals[keep] > limits[keep]):
        warnings.warn("the eigensolver stopped before meeting the shared "
                      "tolerance", RuntimeWarning, stacklevel=2)
    sigma, V = sigma[keep], V[:, keep]

    return mu, back_project(Xc, V, sigma), sigma ** 2 / (n - 1)


def orthogonality_errors(W, block=10):
    """Return ||B^T B - I||_F for the first and the last `block` columns B of W.

    Equal block sizes make the two numbers directly comparable.
    """
    def error(B):
        E = B.T @ B - np.eye(B.shape[1])
        return float(np.sqrt(np.sum(E * E)))
    return error(W[:, :block]), error(W[:, -block:])


# ------------------------------------------------- measurements and picture

def synthetic_ill_conditioned(n=60, d=500, smallest=1e-7, seed=0):
    """SYNTHETIC matrix (not faces) with singular values from 1 to `smallest`.

    Built as A S B^T with orthonormal A, B. The columns of A are orthogonal to
    the all-ones vector, so every column of X has mean zero and centring does
    not change the chosen singular values.
    """
    from .qr import householder_qr
    rng = np.random.default_rng(seed)
    r = n - 1
    A, _ = householder_qr(np.hstack([np.ones((n, 1)), rng.standard_normal((n, r))]))
    B, _ = householder_qr(rng.standard_normal((d, r)))
    sigma = np.logspace(0, np.log10(smallest), r)
    return (A[:, 1:] * sigma) @ B.T, sigma


def save_eigenfaces(mu, W, share, shape, path, title):
    """Mean face on the left, 16 leading eigenfaces on the right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 8))
    grid = fig.add_gridspec(4, 6)
    ax = fig.add_subplot(grid[1:3, 0:2])
    ax.imshow(mu.reshape(shape), cmap="gray", vmin=0, vmax=1)
    ax.set_title("mean face")
    ax.axis("off")
    for i in range(min(16, W.shape[1])):
        ax = fig.add_subplot(grid[i // 4, 2 + i % 4])
        u = W[:, i].reshape(shape)
        # Zero is mid-grey: lighter adds brightness, darker removes it.
        limit = np.max(np.abs(u))
        ax.imshow(u, cmap="gray", vmin=-limit, vmax=limit)
        ax.set_title(f"#{i + 1}: {share[i]:.1%}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(out=None):
    from pathlib import Path
    from .data import checked_split, load_lfw, load_olivetti

    def report(name, X, k):
        for dtype in (np.float64, np.float32):
            _, W, lam = pca_fit(X.astype(dtype), k)
            lead, trail = orthogonality_errors(W.astype(np.float64))
            spread = np.sqrt(lam[0] / lam[-1])
            print(f"{name:20s} {dtype.__name__:8s}{W.shape[1]:5d}{spread:12.1e}"
                  f"{lead:14.1e}{trail:14.1e}{np.finfo(dtype).eps * spread ** 2:14.1e}")

    print("||W^T W - I||_F, first 10 and last 10 components")
    print(f"{'data':20s} {'dtype':8s}{'kept':>5s}{'s1/s_last':>12s}"
          f"{'leading':>14s}{'trailing':>14s}{'eps*(s1/s)^2':>14s}")
    olivetti, lfw = load_olivetti(), load_lfw()
    train, _ = checked_split(olivetti, config.SEEDS[0])
    X = olivetti.X[train]
    report("olivetti", X, len(train) - 1)
    lfw_train, _ = checked_split(lfw, config.SEEDS[0])
    report("lfw", lfw.X[lfw_train], len(lfw_train) - 1)
    S, _ = synthetic_ill_conditioned()
    report("SYNTHETIC (not faces)", S, len(S) - 1)

    mu, W, lam = pca_fit(X, 16)
    _, Xc = center(X)
    total = np.sum(Xc * Xc) / (len(X) - 1)      # = trace of the covariance
    print(f"\nolivetti: first 16 eigenfaces hold {lam.sum() / total:.1%} of the variance")
    stub = any("subspace" in s for s in interfaces.stubs_in_use())
    out = out or Path(__file__).resolve().parent.parent / config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / "eigenfaces_olivetti.png"
    save_eigenfaces(mu, W, lam / total, olivetti.native_shape, path,
                    "Olivetti: mean face and top 16 eigenfaces, with share of variance"
                    + ("\nNOT FINAL: uses the temporary eigensolver stub" if stub else ""))
    print(f"saved {path}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
