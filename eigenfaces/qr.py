"""Householder QR decomposition (owner: D). Plain NumPy only, no library solver."""

import numpy as np


def householder_qr(Z):
    """Factor Z (m x p, m >= p) as Z = Q R, Q m x p orthonormal, R p x p upper triangular.
    Column j uses the mirror H = I - 2 v v^T (|v| = 1) that sends the part of the
    column on and below the diagonal, x, to a multiple of e1. Then H_p...H_1 Z = R,
    so Q = H_1...H_p. Cost: O(m p^2) time, O(m p) memory."""
    Z = np.asarray(Z)
    B = np.array(Z, dtype=Z.dtype if Z.dtype.kind == "f" else float)  # keeps float32
    m, p = B.shape
    mirrors = []                                # v for each column, None = no mirror

    for j in range(p):
        x = B[j:, j]
        norm_x = np.sqrt(np.sum(x * x))
        if norm_x == 0:                         # nothing to zero out: use H = I,
            mirrors.append(None)                # which also avoids dividing by 0
            continue
        # v = x + s |x| e1 with s = sign of x1. Adding two numbers of the same sign
        # loses no digits. NumPy's sign() gives 0 for x1 = 0: then v = x, and H only
        # turns x into -x, so no zeros appear.
        s = 1.0 if x[0] >= 0 else -1.0
        v = x.copy()
        v[0] += s * norm_x
        v = v / np.sqrt(np.sum(v * v))
        # H B = B - 2 v (v^T B): O(m p) per column. Forming H would cost O(m^2 p).
        B[j:, j:] -= 2 * np.outer(v, v @ B[j:, j:])
        B[j + 1:, j] = 0                        # exactly 0; rounding leaves ~1e-16
        mirrors.append(v)
    return build_q(mirrors, m, B.dtype), B[:p, :]


def build_q(mirrors, m, dtype):
    """Thin Q = H_1 H_2 ... H_p times the first p columns of I, where H_j acts on
    rows j..m-1. The product acts right to left, so apply H_p first.
    Cost: O(m p^2)."""
    p = len(mirrors)
    Q = np.eye(m, p, dtype=dtype)
    for j in reversed(range(p)):
        v = mirrors[j]
        if v is not None:
            Q[j:, :] -= 2 * np.outer(v, v @ Q[j:, :])
    return Q
