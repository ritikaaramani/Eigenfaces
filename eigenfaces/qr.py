"""Householder QR decomposition (owner: D). No np.linalg is used here."""

import numpy as np


def householder_qr(Z):
    """Factor Z (m x p, m >= p) as Z = Q R.

    Returns the thin Q (m x p, orthonormal columns) and R (p x p, upper
    triangular). The diagonal of R may be negative: QR is unique only up to
    the sign of each column of Q and matching row of R.

    Idea: a reflector H = I - 2 v v^T / (v^T v) mirrors space across the plane
    perpendicular to v. For each column we pick the mirror that sends the part
    on and below the diagonal, x, onto a multiple of e1, which creates zeros
    below the diagonal:
        H_p ... H_2 H_1 Z = R    so    Z = (H_1 H_2 ... H_p) R = Q R.

    Cost: O(m p^2) time, O(m p) memory.
    """
    Z = np.asarray(Z)
    if Z.ndim != 2 or Z.shape[0] < Z.shape[1]:
        raise ValueError(f"need a 2-D matrix with m >= p, got shape {Z.shape}")
    if not np.all(np.isfinite(Z)):
        raise ValueError("Z contains NaN or infinity")

    # Work on a copy. Keep float32 as float32 (needed for the precision study).
    dtype = Z.dtype if np.issubdtype(Z.dtype, np.floating) else np.float64
    B = np.array(Z, dtype=dtype)
    m, p = B.shape
    reflectors = []

    for j in range(p):
        x = B[j:, j].copy()

        # Zero column: it is already "reduced", so use H = I (no reflection).
        # This also avoids dividing by v^T v = 0.
        biggest = np.max(np.abs(x))
        if biggest == 0:
            reflectors.append(None)
            continue

        # Dividing by the largest entry stops x^2 from over/underflowing.
        # It does not change the direction of v, so H is unchanged.
        x = x / biggest
        norm_x = np.sqrt(np.sum(x * x))

        # v = x + s ||x|| e1. Giving s the sign of x1 means we ADD two numbers
        # of the same sign, so no digits are lost to cancellation.
        # np.sign is wrong here: np.sign(0) = 0 would give v = x, whose mirror
        # sends x to -x and creates no zeros.
        s = 1.0 if x[0] >= 0 else -1.0
        v = x
        v[0] = v[0] + s * norm_x
        v = v / np.sqrt(np.sum(v * v))      # now v^T v = 1, so H = I - 2 v v^T

        # H B = B - 2 v (v^T B). Computing the row v^T B first costs O(mp);
        # forming the m x m matrix H would cost O(m^2 p).
        B[j:, j:] -= 2 * np.outer(v, v @ B[j:, j:])

        # In exact arithmetic H x = -s ||x|| e1, so write that in directly.
        B[j, j] = -s * norm_x * biggest
        B[j + 1:, j] = 0
        reflectors.append(v)

    R = B[:p, :].copy()

    # Q = H_1 H_2 ... H_p applied to the first p columns of I. The reflector
    # nearest the identity acts first, so we go through them in reverse.
    # Q stays orthonormal even if Z is rank deficient, because every H is
    # orthogonal whatever Z contains.
    Q = np.eye(m, p, dtype=dtype)
    for j in reversed(range(p)):
        v = reflectors[j]
        if v is not None:
            # Rows j.. of columns 0..j-1 are still zero, so skip those columns.
            Q[j:, j:] -= 2 * np.outer(v, v @ Q[j:, j:])

    return Q, R
