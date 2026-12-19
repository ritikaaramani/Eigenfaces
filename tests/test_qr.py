"""Tests for householder_qr. np.linalg is used here only as the reference answer."""
import numpy as np
import pytest

from eigenfaces.qr import householder_qr


def check_qr(Z, tol=1e-13):
    """Q has orthonormal columns, R is upper triangular, and QR = Z."""
    Q, R = householder_qr(Z)
    p = Z.shape[1]
    assert np.linalg.norm(Q.T @ Q - np.eye(p)) < tol
    assert np.linalg.norm(Q @ R - Z) <= tol * max(1, np.linalg.norm(Z))
    assert np.all(np.tril(R, -1) == 0)
    return Q, R


@pytest.mark.parametrize("m,p", [(5, 5), (20, 4), (7, 1)])
def test_matches_numpy(m, p):
    Z = np.random.default_rng(0).standard_normal((m, p))
    _, R = check_qr(Z)
    # QR is unique only up to the sign of each row of R, so compare sizes.
    np.testing.assert_allclose(np.abs(R), np.abs(np.linalg.qr(Z)[1]), atol=1e-12)


def test_zero_column_and_first_entry_zero():
    Z = np.random.default_rng(1).standard_normal((6, 4))
    Z[:, 1] = 0
    check_qr(Z)
    check_qr(np.array([[0.0, 1.0], [3.0, 2.0], [4.0, 5.0]]))


def test_numpy_sign_breaks_the_mirror():
    # The first column of the matrix above: x = (0, 3, 4), |x| = 5.
    x = np.array([0.0, 3.0, 4.0])

    def mirror(s):
        v = x.copy()
        v[0] += s * 5.0
        return x - 2 * v * (v @ x) / (v @ v)        # H x

    np.testing.assert_allclose(mirror(1.0), [-5, 0, 0], atol=1e-15)   # our choice
    np.testing.assert_allclose(mirror(np.sign(x[0])), -x)            # sign(0) = 0


def test_float32_stays_float32_and_input_unchanged():
    Z = np.random.default_rng(2).standard_normal((30, 5)).astype(np.float32)
    before = Z.copy()
    Q, R = check_qr(Z, tol=1e-5)
    assert Q.dtype == R.dtype == np.float32
    assert np.array_equal(Z, before)
