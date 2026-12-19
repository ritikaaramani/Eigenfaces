"""Least-squares fit of a log-log slope with our own QR (owner: D)."""

import numpy as np

from .qr import householder_qr


def back_substitution(R, y):
    """Solve R b = y for upper-triangular R, from the last row up:
    b_i = (y_i - sum_{j > i} R_ij b_j) / R_ii. Cost: O(p^2)."""
    p = len(y)
    b = np.zeros(p)
    for i in reversed(range(p)):
        b[i] = (y[i] - np.sum(R[i, i + 1:] * b[i + 1:])) / R[i, i]
    return b


def fit_loglog(sizes, times):
    """Fit log t = intercept + slope * log(size). If t = c * size^b, the slope is b.
    With A = [1, log size] = QR, the best b solves R b = Q^T y; forming A^T A would
    square the condition number. Returns (slope, intercept, residuals, r2). Cost: O(m)."""
    x = np.log(np.asarray(sizes, dtype=float))
    y = np.log(np.asarray(times, dtype=float))
    A = np.column_stack([np.ones(len(x)), x])
    Q, R = householder_qr(A)
    intercept, slope = back_substitution(R, Q.T @ y)
    residuals = y - (intercept + slope * x)
    # R^2 = 1 - (variation left over) / (total variation about the mean).
    r2 = 1 - np.sum(residuals ** 2) / np.sum((y - np.mean(y)) ** 2)
    return float(slope), float(intercept), residuals, float(r2)
