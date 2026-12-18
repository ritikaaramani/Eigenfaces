"""Tests for householder_qr. np.linalg is allowed here, for checking only."""
import numpy as np
import pytest

from eigenfaces.qr import householder_qr


def check_qr(Z, tol=1e-13):
    """Properties every QR must satisfy, with errors relative to the size of Z."""
    Q, R = householder_qr(Z)
    m, p = Z.shape
    assert Q.shape == (m, p) and R.shape == (p, p)
    assert np.linalg.norm(Q.T @ Q - np.eye(p)) < tol
    assert np.linalg.norm(Q @ R - Z) <= tol * np.linalg.norm(Z)
    assert np.all(np.tril(R, -1) == 0)
    return Q, R


@pytest.mark.parametrize("m,p", [(5, 5), (20, 4), (400, 30), (7, 1)])
def test_random_matches_numpy(m, p):
    Z = np.random.default_rng(0).standard_normal((m, p))
    _, R = check_qr(Z)
    R_np = np.linalg.qr(Z)[1]
    # Only the signs may differ, so compare absolute values.
    np.testing.assert_allclose(np.abs(R), np.abs(R_np), atol=1e-12)


@pytest.mark.parametrize("col", [0, 2, 4])
def test_zero_column(col):
    Z = np.random.default_rng(1).standard_normal((10, 5))
    Z[:, col] = 0
    check_qr(Z)


def test_all_zero_matrix():
    check_qr(np.zeros((6, 3)))


def test_first_entry_zero():
    # x1 = 0: np.sign(0) = 0 would fail to create zeros below the diagonal.
    check_qr(np.array([[0.0, 1.0], [3.0, 2.0], [4.0, 5.0]]))


def test_rank_deficient_and_nearly_dependent_columns():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((50, 1))
    check_qr(np.hstack([a, a, 2 * a]))
    # Classical Gram-Schmidt loses orthogonality here; Householder must not.
    check_qr(a + 1e-10 * rng.standard_normal((50, 4)))


def test_one_by_one():
    for value in (3.0, -3.0, 0.0):
        check_qr(np.array([[value]]))


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_extreme_scales(scale):
    Z = scale * np.random.default_rng(3).standard_normal((12, 4))
    Q, R = householder_qr(Z)
    assert np.linalg.norm(Q.T @ Q - np.eye(4)) < 1e-13
    assert np.linalg.norm(Q @ (R / scale) - Z / scale) < 1e-12


def test_float32_stays_float32():
    Z = np.random.default_rng(4).standard_normal((30, 5)).astype(np.float32)
    Q, R = check_qr(Z, tol=1e-5)
    assert Q.dtype == R.dtype == np.float32


def test_input_not_modified():
    Z = np.random.default_rng(5).standard_normal((8, 3))
    before = Z.copy()
    householder_qr(Z)
    assert np.array_equal(Z, before)


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        householder_qr(np.ones((2, 3)))
    with pytest.raises(ValueError):
        householder_qr(np.array([[np.nan], [1.0]]))
