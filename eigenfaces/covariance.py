"""Method 1: PCA by covariance eigendecomposition (owner: A)."""

import numpy as np

from . import config
from .data import center
from .shared import record_iterations, stage, warn_if_fewer
from .subspace import top_k_eigh


def pca_covariance(X, k):
    """PCA of the rows of X (n x d) via the d x d covariance matrix.

    C = Xc^T Xc / (n - 1). Its top eigenvectors are the eigenfaces and its
    eigenvalues are the variance along each one.
    Returns (mu, W, lam), W is d x r with r <= k.
    Cost O(n d^2) for C + O(d^2 k) per solver iteration; memory O(d^2).
    """
    n, d = X.shape
    mu, Xc = center(X)

    with stage("form"):                 # timing for D's benchmark
        C = Xc.T @ Xc / (n - 1)         # d x d: the expensive step

    # Centred rows sum to zero, so rank(Xc) <= n - 1: no more components exist.
    wanted = min(k, n - 1, d)
    with stage("solve"):
        lam, W, n_iter, residuals = top_k_eigh(C, wanted, config.TOL, config.MAX_ITER)
    record_iterations(n_iter)

    # Forming Xc^T Xc squares the condition number, so C carries a rounding
    # error of about eps * lam_1. An eigenvalue below that is pure noise.
    keep = lam > np.finfo(C.dtype).eps * lam[0]
    warn_if_fewer(int(np.sum(keep)), k)
    return mu, W[:, keep], lam[keep]
