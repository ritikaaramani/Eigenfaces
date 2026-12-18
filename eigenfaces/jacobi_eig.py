"""Jacobi eigenvalue algorithm for a small symmetric matrix T (owner: C).

Used by A's subspace iteration to solve the small k x k Rayleigh-Ritz problem.
"""

import numpy as np

from .config import JACOBI_MAX_SWEEPS, JACOBI_TOL


def off_norm(T):
    """off(T) = sqrt(sum of the squared off-diagonal entries). Cost O(p^2)."""
    off_diagonal = T - np.diag(np.diag(T))
    return np.sqrt(np.sum(off_diagonal ** 2))


def rotate(T, V, p, q):
    """One Jacobi rotation J that makes T[p, q] zero: T <- J^T T J, V <- V J.

    tau = (T_qq - T_pp) / (2 T_pq), t = sgn(tau) / (|tau| + sqrt(1 + tau^2)),
    c = 1 / sqrt(1 + t^2), s = t c. Cost O(p) (only rows/columns p, q change).
    """
    tau = (T[q, q] - T[p, p]) / (2 * T[p, q])
    # Not np.sign: np.sign(0) = 0 would give t = 0 (no rotation) when T_pp = T_qq.
    sign = 1.0 if tau >= 0 else -1.0
    t = sign / (abs(tau) + np.sqrt(1 + tau * tau))   # smaller root: |angle| <= 45 deg
    c = 1 / np.sqrt(1 + t * t)
    s = t * c

    # Columns p and q of T:  T <- T J
    Tp, Tq = T[:, p].copy(), T[:, q].copy()
    T[:, p], T[:, q] = c * Tp - s * Tq, s * Tp + c * Tq
    # Rows p and q of T:  T <- J^T T
    Tp, Tq = T[p, :].copy(), T[q, :].copy()
    T[p, :], T[q, :] = c * Tp - s * Tq, s * Tp + c * Tq
    T[p, q] = T[q, p] = 0.0          # exactly zero in exact arithmetic
    # Columns p and q of V:  V <- V J  (V collects all the rotations)
    Vp, Vq = V[:, p].copy(), V[:, q].copy()
    V[:, p], V[:, q] = c * Vp - s * Vq, s * Vp + c * Vq


def jacobi_eigh(T, tol=JACOBI_TOL, max_sweeps=JACOBI_MAX_SWEEPS):
    """Eigenvalues and eigenvectors of a symmetric matrix: T = V diag(vals) V^T.

    Sweep over all pairs p < q, rotating each T[p, q] to zero, until
    off(T) < tol * ||T||_F. Returns (vals, V), largest eigenvalue first.
    Cost O(p^3) per sweep, usually 5-10 sweeps; memory O(p^2).
    """
    T = np.array(T)                  # a copy: the caller's matrix is not changed
    n = T.shape[0]
    V = np.eye(n, dtype=T.dtype)
    norm_T = np.sqrt(np.sum(T ** 2))
    # No precision can get below its own rounding error eps (matters for float32).
    tol = max(tol, np.finfo(T.dtype).eps)

    for sweep in range(max_sweeps):
        if off_norm(T) < tol * norm_T:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                # An entry at rounding level cannot stop convergence: skip it.
                if abs(T[p, q]) > np.finfo(T.dtype).eps * norm_T:
                    rotate(T, V, p, q)

    vals = np.diag(T)
    order = np.argsort(-vals)        # largest first
    return vals[order], V[:, order]
