"""Tests for check_handoff.py: it must accept correct code and catch broken code.
Correct code here means the np.linalg reference versions below (allowed in tests)."""
import numpy as np

import check_handoff as ch
from eigenfaces import lsfit, qr


def good_solver(A, k, tol, max_iter):
    """Top-k eigenpairs of symmetric A from np.linalg.eigh, largest first."""
    vals, vecs = np.linalg.eigh(A)
    vals, vecs = vals[::-1][:k], vecs[:, ::-1][:, :k]
    r = A @ vecs - vecs * vals
    residuals = np.sqrt(np.sum(r * r, axis=0)) / np.abs(vals)
    return vals, vecs, 1, residuals


def good_method(X, k):
    """PCA from np.linalg.svd of the centred data: a correct Method 2."""
    mu = X.mean(axis=0)
    _, sigma, Ut = np.linalg.svd(X - mu, full_matrices=False)
    keep = sigma[:k] > max(X.shape) * np.finfo(X.dtype).eps * sigma[0]
    return mu, Ut[:k].T[:, keep], sigma[:k][keep] ** 2 / (len(X) - 1)


def covariance_method(X, k):
    """PCA from np.linalg.eigh of C = Xc^T Xc / (n - 1): a correct Method 1, but
    it forms X^T X, so it must fail Method 2's small-singular-value check."""
    mu = X.mean(axis=0)
    Xc = X - mu
    lam, W = np.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    lam, W = lam[::-1][:k], W[:, ::-1][:, :k]
    keep = lam > np.finfo(X.dtype).eps * lam[0]
    return mu, W[:, keep], lam[keep]


def test_correct_code_passes():
    # covariance_method may keep 11 or 12 columns when k is above the rank
    # (the 12th is rounding error); the checker reads r from W.shape[1].
    assert ch.check_solver(good_solver) == []
    assert ch.check_both_methods(good_method) == []
    assert ch.check_both_methods(covariance_method) == []


def test_broken_solver_is_caught():
    def unsorted(A, k, tol, max_iter):
        vals, vecs, n_iter, res = good_solver(A, k, tol, max_iter)
        return vals[::-1], vecs[:, ::-1], n_iter, res

    def stretched(A, k, tol, max_iter):
        vals, vecs, n_iter, res = good_solver(A, k, tol, max_iter)
        return vals, 2 * vecs, n_iter, res

    assert "not sorted" in " ".join(ch.check_solver(unsorted))
    assert "not orthonormal" in " ".join(ch.check_solver(stretched))


def test_broken_method_is_caught():
    def wrong_scale(X, k):                      # sigma^2 instead of sigma^2/(n-1)
        mu, W, lam = good_method(X, k)
        return mu, W, lam * (len(X) - 1)

    def wrong_mean(X, k):
        mu, W, lam = good_method(X, k)
        return 0 * mu, W, lam

    def wrong_space(X, k):
        mu, W, lam = good_method(X, k)
        return mu, np.roll(W, 1, axis=0), lam

    assert "sigma^2 / (n - 1)" in " ".join(ch.check_both_methods(wrong_scale))
    assert "mu is not the mean" in " ".join(ch.check_both_methods(wrong_mean))
    assert "wrong space" in " ".join(ch.check_both_methods(wrong_space))


def test_hidden_x_transpose_x_is_caught():
    # covariance_method forms C = Xc^T Xc / (n - 1): right on faces, but it is not
    # a direct SVD, so the tiny singular values must give it away.
    assert ch.check_small_singular_values(good_method) == []
    assert "as if X^T X" in " ".join(
        ch.check_small_singular_values(covariance_method))


def test_banned_calls_are_found():
    assert "np.linalg" in " ".join(ch.banned_calls(good_solver))   # this file uses it
    assert ch.banned_calls(qr.householder_qr) == []
    assert ch.banned_calls(lsfit.fit_loglog) == []
    # A's subspace.py says "No np.linalg is used here." in its docstring: not a call.
    from eigenfaces import subspace
    assert ch.banned_calls(subspace.top_k_eigh) == []


def test_exit_code(capsys):
    # No stand-in is left, so A's and B's real code must give READY (exit code 0).
    assert ch.main() == 0 and "READY" in capsys.readouterr().out
