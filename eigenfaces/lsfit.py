"""Least-squares fit of a log-log slope, by QR (owner: D). No np.linalg or
np.polyfit is used here."""

from dataclasses import dataclass

import numpy as np

from .qr import householder_qr


def back_substitution(R, y):
    """Solve R b = y for upper triangular R.

    The last equation has one unknown. Once that is known, the one above it has
    one unknown left, and so on upwards. Cost O(p^2).
    """
    R, y = np.asarray(R, float), np.asarray(y, float)
    p = len(y)
    # A diagonal entry that is zero, up to rounding, means the columns are
    # linearly dependent and there is no unique solution.
    if np.min(np.abs(np.diag(R))) <= p * np.finfo(float).eps * np.max(np.abs(R)):
        raise ValueError("the columns are linearly dependent: no unique solution")
    b = np.zeros(p)
    for i in reversed(range(p)):
        b[i] = (y[i] - np.sum(R[i, i + 1:] * b[i + 1:])) / R[i, i]
    return b


def least_squares(A, y):
    """Find b minimising ||A b - y||.

    At the minimum the residual is orthogonal to every column of A:
        A^T A b = A^T y.
    With A = QR and Q^T Q = I this becomes R^T R b = R^T Q^T y, so R b = Q^T y.
    Solving that avoids A^T A, whose condition number is the square of A's.
    """
    Q, R = householder_qr(np.asarray(A, float))
    return back_substitution(R, Q.T @ np.asarray(y, float))


@dataclass(frozen=True)
class LogLogFit:
    a: float                    # intercept: t = exp(a) * size^b
    b: float                    # slope: the measured exponent
    residuals: np.ndarray       # log t - fitted log t
    r2: float                   # 1 = perfect straight line

    def predict(self, sizes):
        return np.exp(self.a + self.b * np.log(sizes))


def fit_loglog(sizes, times):
    """Fit log t = a + b log(size).

    If t = c * size^b, taking logs gives a straight line whose slope is the
    exponent b, so b can be compared directly with the big-O analysis.
    """
    sizes, times = np.asarray(sizes, float), np.asarray(times, float)
    if sizes.shape != times.shape or np.any(sizes <= 0) or np.any(times <= 0):
        raise ValueError("sizes and times must be positive and equally long")
    if len(np.unique(sizes)) < 2:
        raise ValueError("a slope needs at least 2 different sizes")
    x, y = np.log(sizes), np.log(times)
    a, b = least_squares(np.column_stack([np.ones_like(x), x]), y)
    residuals = y - (a + b * x)
    # R^2 = 1 - (variation left over) / (total variation about the mean).
    total = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - np.sum(residuals ** 2) / total if total > 0 else float("nan")
    return LogLogFit(float(a), float(b), residuals, float(r2))
