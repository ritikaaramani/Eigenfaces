"""One-sided (Hestenes) Jacobi SVD (owner: B)."""

import numpy as np
from . import config


def _round_robin_pairs(m):
    """Generating m - 1 rounds of disjoint index pairs for m columns (m even)."""
    order = list(range(m))
    rounds = []
    for _ in range(m - 1):
        half = m // 2
        left = order[:half]
        right = order[half:][::-1]
        rounds.append((np.array(left), np.array(right)))
        # Keep index 0 fixed and rotate the rest clockwise
        order = [order[0]] + [order[-1]] + order[1:-1]
    return rounds


def jacobi_svd(A, tol=config.TOL, max_sweeps=config.MAX_ITER):
    """Computing thin SVD:  A = U diag(S) V^T using one-sided Jacobi rotations.

    Works on columns of A (d x n) until all column pairs are orthogonal.
    Preserves the floating-point dtype of A (e.g. float32 stays float32).
    Returns U (d x n), S (n,), V (n x n), n_sweeps.
    """
    A = np.asarray(A)
    dtype = A.dtype if np.issubdtype(A.dtype, np.floating) else np.float64
    A = np.array(A, dtype=dtype, copy=True)
    d, n = A.shape

    # Never ask for tighter accuracy than the dtype's own machine epsilon
    eps = float(np.finfo(dtype).eps)
    tol = max(tol, eps)

    # padding with one dummy zero column when n is odd so round-robin pairing works
    padded = (n % 2 == 1)
    if padded:
        A = np.hstack([A, np.zeros((d, 1), dtype=dtype)])
        m = n + 1
    else:
        m = n

    V = np.eye(m, dtype=dtype)
    rounds = _round_robin_pairs(m)
    n_sweeps = 0

    for _ in range(max_sweeps):
        rotated = False
        n_sweeps += 1

        for p_idx, q_idx in rounds:
            ap = A[:, p_idx]
            aq = A[:, q_idx]

            # Dot products for all disjoint pairs at once
            alpha = np.sum(ap * ap, axis=0)
            beta = np.sum(aq * aq, axis=0)
            gamma = np.sum(ap * aq, axis=0)

            # Only rotating pairs that are not yet orthogonal
            mask = np.abs(gamma) > tol * np.sqrt(alpha * beta)
            if not np.any(mask):
                continue

            rotated = True
            p = p_idx[mask]
            q = q_idx[mask]

            zeta = (beta[mask] - alpha[mask]) / (2.0 * gamma[mask])
            sign = np.where(zeta >= 0.0, 1.0, -1.0)
            t = sign / (np.abs(zeta) + np.sqrt(1.0 + zeta * zeta))
            c = (1.0 / np.sqrt(1.0 + t * t)).astype(dtype)
            s = (t * c).astype(dtype)

            # Rotating columns of A
            ap_old = A[:, p].copy()
            aq_old = A[:, q].copy()
            A[:, p] = c * ap_old - s * aq_old
            A[:, q] = s * ap_old + c * aq_old

            # Applying the same rotation to V
            vp_old = V[:, p].copy()
            vq_old = V[:, q].copy()
            V[:, p] = c * vp_old - s * vq_old
            V[:, q] = s * vp_old + c * vq_old

        if not rotated:
            break

    # Removing dummy column if padded earlier
    if padded:
        A = A[:, :n]
        V = V[:n, :n]

    # Column norms are the singular values; normalized columns are U
    S = np.sqrt(np.sum(A * A, axis=0)).astype(dtype)
    U = np.zeros_like(A)
    nonzero = S > 0
    U[:, nonzero] = A[:, nonzero] / S[nonzero]

    # Sorting descending by singular value
    idx = np.argsort(-S)
    return U[:, idx], S[idx], V[:, idx], n_sweeps