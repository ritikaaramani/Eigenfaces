"""Validation maths: principal angles and Eckart-Young error (owner: B)."""

import numpy as np

from .data import center
from .jacobi_svd import jacobi_svd


def principal_angles(W1, W2):
    """Returning principal angles (in radians) between subspaces W1 and W2 (d x k).

    Uses Jacobi SVD on W1^T W2 so eigenvector sign flips do not matter.
    """
    M = W1.T @ W2
    _, S, _, _ = jacobi_svd(M)
    cos_angles = np.clip(S, 0.0, 1.0)
    return np.arccos(cos_angles)


def eckart_young_errors(X, k_values):
    """Comparing measured reconstruction error vs theoretical tail sum of sigma^2.

    Returns (measured_errors, theoretical_errors) for each k in k_values.
    """
    _, X_centered = center(X)
    U, S, _, _ = jacobi_svd(X_centered.T)

    measured = []
    theoretical = []
    for k in k_values:
        W = U[:, :k]
        X_hat = (X_centered @ W) @ W.T
        diff = X_centered - X_hat
        measured.append(float(np.sum(diff * diff)))
        theoretical.append(float(np.sum(S[k:] ** 2)))

    return np.array(measured), np.array(theoretical)