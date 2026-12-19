"""Method 2: PCA by direct SVD without forming X^T X (owner: B)."""

import numpy as np

from . import config
from .data import center
from .jacobi_svd import jacobi_svd
from .shared import record_iterations, stage, warn_if_fewer


def pca_svd(X, k):
    """Fit PCA on data matrix X (n x d) using direct Jacobi SVD.

    Returns:
        mu  : (d,) mean face
        W   : (d, r) top-r eigenfaces as unit columns (r <= k)
        lam : (r,) top-r covariance eigenvalues, largest first
    """
    X = np.asarray(X)
    n, d = X.shape
    mu, Xc = center(X)
    dtype = Xc.dtype

    # Running Jacobi SVD on Xc^T (d x n) so columns are the faces
    with stage("solve"):
        U, S, _, n_sweeps = jacobi_svd(Xc.T, tol=config.TOL, max_sweeps=config.MAX_ITER)
    record_iterations(n_sweeps)

    # Dropping components that are only rounding error (sigma <= max(n, d) * eps * sigma_1)
    eps = float(np.finfo(dtype).eps)
    max_k = min(k, n - 1, d)
    if len(S) == 0 or S[0] == 0:
        kept = 0
    else:
        cutoff = max(n, d) * eps * S[0]
        kept = min(int(np.sum(S > cutoff)), max_k)

    warn_if_fewer(kept, k)

    W = U[:, :kept]
    lam = ((S[:kept] ** 2) / (n - 1)).astype(dtype)
    return mu, W, lam