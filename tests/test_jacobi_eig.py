"""Tests for jacobi_eigh. np.linalg is allowed here, for checking only."""
import warnings

import numpy as np
import pytest

from eigenfaces.jacobi_eig import jacobi_eigh


def check_eigh(T, tol=1e-11):
    """Properties every eigendecomposition must satisfy, plus np.linalg.eigh."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # failing to converge fails the test
        vals, V = jacobi_eigh(T)
    n = T.shape[0]
    size = np.linalg.norm(T)
    assert vals.shape == (n,) and V.shape == (n, n)
    assert np.linalg.norm(V.T @ V - np.eye(n)) < tol
    assert np.linalg.norm(V @ np.diag(vals) @ V.T - T) <= tol * size
    assert np.all(np.diff(vals) <= 0)
    vals_np = np.linalg.eigh(T)[0][::-1]
    assert np.max(np.abs(vals - vals_np)) <= tol * size
    return vals, V


def random_symmetric(n, seed):
    A = np.random.default_rng(seed).standard_normal((n, n))
    return (A + A.T) / 2


@pytest.mark.parametrize("n", [2, 3, 10, 40])
def test_random_matches_numpy(n):
    T = random_symmetric(n, seed=n)
    _, V = check_eigh(T)
    # Random eigenvalues are distinct, so each vector matches up to its sign.
    V_np = np.linalg.eigh(T)[1][:, ::-1]
    cosines = np.abs(np.sum(V * V_np, axis=0))
    np.testing.assert_allclose(cosines, 1, atol=1e-9)


def test_hand_example_with_equal_diagonal():
    # [[2,1],[1,2]] has eigenvalues 3 and 1, vectors (1,1) and (1,-1) over
    # sqrt(2). Here tau = 0, so np.sign(0) = 0 would never rotate.
    vals, V = check_eigh(np.array([[2.0, 1.0], [1.0, 2.0]]))
    np.testing.assert_allclose(vals, [3, 1], atol=1e-14)
    np.testing.assert_allclose(np.abs(V), np.sqrt(0.5), atol=1e-14)


def test_equal_diagonal_entries_larger():
    T = random_symmetric(8, seed=1)
    np.fill_diagonal(T, 5.0)
    check_eigh(T)


def test_repeated_eigenvalues():
    Q = np.linalg.qr(np.random.default_rng(2).standard_normal((6, 6)))[0]
    expected = np.array([4.0, 4.0, 4.0, 1.0, 1.0, -2.0])
    T = Q @ np.diag(expected) @ Q.T
    vals, _ = check_eigh((T + T.T) / 2)
    np.testing.assert_allclose(vals, expected, atol=1e-12)


def test_rank_one_all_ones():
    # All-ones n x n: eigenvalue n once, and 0 repeated n - 1 times.
    vals, _ = check_eigh(np.ones((7, 7)))
    np.testing.assert_allclose(vals, [7, 0, 0, 0, 0, 0, 0], atol=1e-13)


def test_zero_matrix():
    vals, V = jacobi_eigh(np.zeros((4, 4)))
    assert np.array_equal(vals, np.zeros(4))
    assert np.array_equal(V, np.eye(4))


def test_already_diagonal_gets_sorted():
    vals, _ = check_eigh(np.diag([1.0, 5.0, -3.0]))
    np.testing.assert_allclose(vals, [5, 1, -3])


def test_one_by_one():
    for value in (3.0, -3.0, 0.0):
        vals, V = jacobi_eigh(np.array([[value]]))
        assert vals[0] == value and V[0, 0] == 1


def test_widely_spread_eigenvalues():
    # Like the Ritz matrix from a covariance: values over 10 orders of magnitude.
    Q = np.linalg.qr(np.random.default_rng(3).standard_normal((12, 12)))[0]
    T = Q @ np.diag(np.logspace(0, -10, 12)) @ Q.T
    check_eigh((T + T.T) / 2)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_extreme_scales(scale):
    T = random_symmetric(6, seed=4)
    vals, _ = jacobi_eigh(scale * T)
    np.testing.assert_allclose(vals / scale, np.linalg.eigh(T)[0][::-1], atol=1e-12)


def test_float32_stays_float32_and_converges():
    T = random_symmetric(10, seed=5).astype(np.float32)
    vals, V = check_eigh(T, tol=1e-5)
    assert vals.dtype == V.dtype == np.float32


def test_input_not_modified():
    T = random_symmetric(5, seed=6)
    before = T.copy()
    jacobi_eigh(T)
    assert np.array_equal(T, before)


def test_warns_if_not_converged():
    with pytest.warns(RuntimeWarning, match="did not converge"):
        jacobi_eigh(random_symmetric(20, seed=7), max_sweeps=1)


def test_bad_input_rejected():
    for bad in (np.ones((2, 3)), np.array([[1.0, 2.0], [0.0, 1.0]]),
                np.array([[np.nan]])):
        with pytest.raises(ValueError):
            jacobi_eigh(bad)
