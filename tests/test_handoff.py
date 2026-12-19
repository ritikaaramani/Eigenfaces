"""Tests for check_handoff.py: it must accept correct code and catch broken code.
Correct code here means the np.linalg stand-ins in interfaces.py."""
import numpy as np
import pytest

import check_handoff as ch
from eigenfaces import interfaces, lsfit, qr

pytestmark = pytest.mark.filterwarnings(
    "ignore::eigenfaces.interfaces.TemporaryStubWarning")

good_solver = interfaces._stub_top_k_eigh
good_method = interfaces._stub_pca_svd


def test_correct_code_passes():
    # Method 1's stand-in may keep 11 or 12 columns when k is above the rank
    # (the 12th is rounding error); the checker reads r from W.shape[1].
    assert ch.check_solver(good_solver) == []
    assert ch.check_both_methods(good_method) == []
    assert ch.check_both_methods(interfaces._stub_pca_covariance) == []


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
    # Method 1's stand-in forms C = Xc^T Xc / (n - 1): right on faces, but it is not
    # a direct SVD, so the tiny singular values must give it away.
    assert ch.check_small_singular_values(good_method) == []
    assert "as if X^T X" in " ".join(
        ch.check_small_singular_values(interfaces._stub_pca_covariance))


def test_banned_calls_are_found():
    assert "np.linalg" in " ".join(ch.banned_calls(good_solver))   # the stubs use it
    assert ch.banned_calls(qr.householder_qr) == []
    assert ch.banned_calls(lsfit.fit_loglog) == []
    # A's subspace.py says "No np.linalg is used here." in its docstring: not a call.
    from eigenfaces import subspace
    assert ch.banned_calls(subspace.top_k_eigh) == []


def test_exit_code(capsys):
    # 2 while any stub remains; 0 (READY) once all three parts are real and pass.
    if interfaces.stubs_in_use():
        assert ch.main() == 2 and "STUB" in capsys.readouterr().out
    else:
        assert ch.main() == 0 and "READY" in capsys.readouterr().out
