"""Subspace iteration with Rayleigh-Ritz: the shared eigensolver (owner: A).

Finds the k largest eigenvalues and their eigenvectors of a symmetric matrix A.
Method 1 calls it on the covariance matrix C (d x d), and Method 3 calls it on
the Gram matrix G (n x n). No library eigensolver is used here.
"""

import numpy as np

from . import config
from .jacobi_eig import jacobi_eigh
from .qr import householder_qr

# Extra vectors carried beyond the k we want. Vector i converges like
# (lam_{k+p+1} / lam_i)^iterations, so more extra vectors = fewer iterations,
# but each iteration costs more. 10 is the top of the 5 to 10 range that the
# architecture PDF suggests.
EXTRA_VECTORS = 10
SEED = 0


def top_k_eigh(A, k, tol=config.TOL, max_iter=config.MAX_ITER):
    """Top-k eigenpairs of a symmetric matrix A (m x m), largest first.

    Returns (vals, vecs, n_iter, residuals):
        vals       k eigenvalues, largest first
        vecs       m x k, column i is the eigenvector for vals[i]
        n_iter     number of iterations used
        residuals  ||A v_i - lam_i v_i|| / |lam_i| for each pair

    Cost: O(m^2 b) per iteration with b = k + EXTRA_VECTORS; memory O(m b).
    """
    m = A.shape[0]
    b = min(k + EXTRA_VECTORS, m)       # block size: never more vectors than m

    # Step 1: a random starting block, made orthonormal with D's QR.
    rng = np.random.default_rng(SEED)
    start = rng.standard_normal((m, b)).astype(A.dtype)
    Q, _ = householder_qr(start)

    for n_iter in range(1, max_iter + 1):
        # Step 2: multiply by A. Each column is pulled towards the directions
        # with the largest eigenvalues.
        AQ = A @ Q

        # Step 3: Rayleigh-Ritz. T = Q^T A Q is "A as seen from inside the
        # block": only b x b. Solve it exactly with C's Jacobi solver, then
        # rotate the block so its columns become the eigenvector estimates.
        T = Q.T @ AQ
        T = (T + T.T) / 2               # remove the rounding asymmetry
        vals, S = jacobi_eigh(T)        # comes back largest first
        Q = Q @ S
        AQ = AQ @ S                     # this equals A @ (new Q): no new multiply

        # Step 4: how wrong is each pair? For an exact pair, A q = lam q.
        R = AQ[:, :k] - Q[:, :k] * vals[:k]
        tiny = np.finfo(A.dtype).tiny   # avoids 0/0 when an eigenvalue is 0
        residuals = np.sqrt(np.sum(R * R, axis=0)) / np.maximum(np.abs(vals[:k]), tiny)

        # Step 5: the team-wide stopping rule.
        if np.all(residuals <= config.residual_limits(vals[:k], tol, A.dtype)):
            break

        # Step 6: not there yet. Orthonormalise A Q to get the next block.
        # Without this every column would collapse onto the top eigenvector.
        Q, _ = householder_qr(AQ)

    return vals[:k], Q[:, :k], n_iter, residuals
