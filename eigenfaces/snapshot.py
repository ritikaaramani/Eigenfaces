"""Method 3: snapshot PCA, also called the Gram matrix trick (owner: C)."""

import numpy as np

from . import config, interfaces
from .data import center
from .shared import record_iterations, stage, warn_if_fewer


def pca_fit(X, k):
    """PCA of the rows of X (n x d) via the small n x n matrix G = Xc Xc^T.

    If G v = sigma^2 v, then (Xc^T Xc)(Xc^T v) = sigma^2 (Xc^T v): so
    u = Xc^T v / sigma is an eigenface. Returns (mu, W, lam), W is d x r, r <= k.
    Cost O(n^2 d) for G + O(n^2 k) per solver iteration + O(n d k) for W.
    """
    n = X.shape[0]
    mu, Xc = center(X)
    with stage("form"):                 # timing for D's benchmark
        G = Xc @ Xc.T                   # n x n inner products between faces

    # Centred rows sum to zero, so rank(Xc) <= n - 1: no more components exist.
    k = min(k, n - 1)
    with stage("solve"):
        # A's shared eigensolver, the same one Method 1 uses on C.
        vals, V, n_iter, residuals = interfaces.top_k_eigh(G, k, config.TOL,
                                                           config.MAX_ITER)
    record_iterations(n_iter)

    # G is positive semi-definite, so a negative eigenvalue is rounding error.
    sigma = np.sqrt(np.maximum(vals, 0))
    # Forming G squares the condition number: its rounding error is about
    # eps * sigma_1^2, so any sigma below sqrt(eps) * sigma_1 is pure noise,
    # and dividing by it below would blow that noise up.
    keep = sigma > np.sqrt(np.finfo(X.dtype).eps) * sigma[0]
    sigma, V = sigma[keep], V[:, keep]
    warn_if_fewer(len(sigma), k)

    # Back-projection u_i = Xc^T v_i / sigma_i (||Xc^T v_i|| = sigma_i).
    # Deliberately NOT re-orthonormalised: the 1/sigma error it leaves in the
    # trailing columns is what experiments/amplification.py measures.
    W = Xc.T @ V / sigma
    lam = sigma ** 2 / (n - 1)          # eigenvalues of the covariance matrix
    return mu, W, lam
