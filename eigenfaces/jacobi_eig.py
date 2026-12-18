"""Jacobi eigenvalue algorithm for small symmetric matrices (owner: C).

No np.linalg is used here.
"""

import math
import warnings

import numpy as np

from .config import JACOBI_MAX_SWEEPS, JACOBI_TOL


def off_norm(T):
    """off(T) = sqrt(sum of squared off-diagonal entries)."""
    off = T - np.diag(np.diag(T))
    return float(np.sqrt(np.sum(off * off)))


def jacobi_eigh(T, tol=JACOBI_TOL, max_sweeps=JACOBI_MAX_SWEEPS):
    """Solve T = V diag(vals) V^T for a symmetric p x p matrix T.

    Returns (vals, V): eigenvalues in descending order, and eigenvectors as
    the matching columns of V.

    Idea: rotate in the (p, q) plane by the angle that makes T[p, q] zero.
    A rotation J keeps ||T||_F fixed but moves weight onto the diagonal:
        off(J^T T J)^2 = off(T)^2 - 2 T[p, q]^2,
    so repeated sweeps over all pairs drive T to a diagonal matrix.

    Stops when off(T) < tol * ||T||_F. No precision can do better than about
    its own eps, so tol is raised to eps if it is smaller (matters for float32).

    Cost: O(p^3) time per sweep, usually 5-10 sweeps; O(p^2) memory.
    """
    T = np.asarray(T)
    if T.ndim != 2 or T.shape[0] != T.shape[1] or T.shape[0] == 0:
        raise ValueError(f"T must be square and non-empty, got shape {T.shape}")
    if not np.all(np.isfinite(T)):
        raise ValueError("T contains NaN or infinity")

    dtype = T.dtype if np.issubdtype(T.dtype, np.floating) else np.float64
    T = np.array(T, dtype=dtype)
    n = T.shape[0]
    V = np.eye(n, dtype=dtype)

    # Zero matrix: every eigenvalue is 0 and any orthonormal basis will do.
    scale = float(np.max(np.abs(T)))
    if scale == 0:
        return np.zeros(n, dtype=dtype), V

    # Eigenvalues scale with T, so solve T/scale and multiply back at the end.
    # This stops the squares below from over/underflowing.
    T = T / scale

    eps = float(np.finfo(dtype).eps)
    norm_T = float(np.sqrt(np.sum(T * T)))
    if np.max(np.abs(T - T.T)) > math.sqrt(eps) * norm_T:
        raise ValueError("T is not symmetric")
    T = (T + T.T) / 2       # remove rounding-level asymmetry, e.g. from Q^T A Q

    target = max(tol, eps) * norm_T
    # If every off-diagonal entry is below this, then off(T) < eps * ||T||_F.
    # So skipping such pairs can never stop us from reaching the target.
    negligible = eps * norm_T / n

    for _ in range(max_sweeps):
        if off_norm(T) < target:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                Tpq = float(T[p, q])
                if abs(Tpq) <= negligible:
                    continue

                # T[p, q] becomes 0 when t = tan(angle) solves
                # t^2 + 2 tau t - 1 = 0. We take the smaller root, so the
                # angle is at most 45 degrees, which is needed for convergence.
                tau = (float(T[q, q]) - float(T[p, p])) / (2 * Tpq)
                # np.sign is wrong here: equal diagonal entries give tau = 0
                # and np.sign(0) = 0, i.e. no rotation, when 45 degrees is needed.
                s = 1.0 if tau >= 0 else -1.0
                t = s / (abs(tau) + math.sqrt(1 + tau * tau))
                c = 1 / math.sqrt(1 + t * t)
                s_rot = t * c

                # T <- J^T T J: rotate columns p, q and then rows p, q.
                _rotate_columns(T, p, q, c, s_rot)
                _rotate_columns(T.T, p, q, c, s_rot)    # T.T is a view of T
                T[p, q] = T[q, p] = 0       # exactly zero in theory

                # V <- V J collects the rotations; its columns end up as the
                # eigenvectors.
                _rotate_columns(V, p, q, c, s_rot)
    else:
        if off_norm(T) >= target:
            warnings.warn(
                f"jacobi_eigh did not converge in {max_sweeps} sweeps: "
                f"off(T)/||T||_F = {off_norm(T) / norm_T:.2e}", RuntimeWarning)

    vals = np.diag(T) * scale
    order = np.argsort(-vals, kind="stable")
    return vals[order], V[:, order]


def _rotate_columns(M, p, q, c, s):
    """M <- M J in place, where J is the identity except for
    J[p,p] = J[q,q] = c, J[p,q] = s, J[q,p] = -s."""
    old_p = M[:, p].copy()
    old_q = M[:, q].copy()
    M[:, p] = c * old_p - s * old_q
    M[:, q] = s * old_p + c * old_q
