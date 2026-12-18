"""Tests for the Jacobi eigenvalue algorithm. np.linalg is used only to check."""
import numpy as np

from eigenfaces.jacobi_eig import jacobi_eigh


def random_symmetric(n=6, seed=0):
    M = np.random.default_rng(seed).standard_normal((n, n))
    return (M + M.T) / 2


def test_matches_numpy():
    T = random_symmetric()
    vals, V = jacobi_eigh(T)
    expected = np.linalg.eigvalsh(T)[::-1]          # largest first
    np.testing.assert_allclose(vals, expected, atol=1e-12)


def test_eigenvectors_are_orthonormal():
    _, V = jacobi_eigh(random_symmetric())
    np.testing.assert_allclose(V.T @ V, np.eye(6), atol=1e-12)


def test_rebuilds_T():
    T = random_symmetric()
    vals, V = jacobi_eigh(T)
    np.testing.assert_allclose(V @ np.diag(vals) @ V.T, T, atol=1e-12)


def test_equal_diagonal_entries():
    # tau = 0 here: a 45 degree rotation is needed. np.sign(0) = 0 would fail.
    T = np.array([[2.0, 1.0], [1.0, 2.0]])
    vals, V = jacobi_eigh(T)
    np.testing.assert_allclose(vals, [3.0, 1.0], atol=1e-14)
    np.testing.assert_allclose(V @ np.diag(vals) @ V.T, T, atol=1e-14)


def test_input_is_not_changed():
    T = random_symmetric()
    before = T.copy()
    jacobi_eigh(T)
    np.testing.assert_array_equal(T, before)
