"""Tests for snapshot PCA and the shared interface. np.linalg and sklearn are
used here for checking only."""
import warnings

import numpy as np
import pytest
from sklearn.decomposition import PCA

from eigenfaces import interfaces
from eigenfaces.data import checked_split, load_olivetti
from eigenfaces.snapshot import (orthogonality_errors, pca_fit,
                                 synthetic_ill_conditioned)

pytestmark = pytest.mark.filterwarnings(
    "ignore::eigenfaces.interfaces.TemporaryStubWarning")


@pytest.fixture(scope="module")
def faces():
    data = load_olivetti()
    return data.X[checked_split(data, 0)[0]]        # 280 training faces


def subspace_gap(W1, W2):
    """Sine of the largest principal angle: 0 if the subspaces are the same.

    It does not depend on the signs of the columns. The part of W2 that lies
    outside span(W1) stays accurate for tiny angles, where 1 - cos does not.
    """
    W1, W2 = np.linalg.qr(W1)[0], np.linalg.qr(W2)[0]
    return np.linalg.norm(W2 - W1 @ (W1.T @ W2), 2)


# dtype, allowed error for well-conditioned data
DTYPES = [(np.float64, 1e-12), (np.float32, 1e-4)]


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("n,d", [(30, 200), (60, 12)])
def test_matches_sklearn_on_random_data(n, d, dtype, tol):
    # Random data plus a non-zero mean; well conditioned, so strict checks apply.
    X = np.random.default_rng(0).standard_normal((n, d)) + 3
    mu, W, lam = pca_fit(X.astype(dtype), 8)
    ref = PCA(8, svd_solver="full").fit(X)
    assert W.shape == (d, 8) and lam.shape == (8,)
    assert mu.dtype == W.dtype == lam.dtype == dtype
    assert np.all(np.diff(lam) <= 0)
    np.testing.assert_allclose(mu, ref.mean_, atol=tol)
    np.testing.assert_allclose(lam, ref.explained_variance_, rtol=tol)
    assert np.linalg.norm(W.T @ W - np.eye(8)) < tol
    assert subspace_gap(W, ref.components_.T) < 10 * tol


@pytest.mark.parametrize("dtype,tol", DTYPES)
def test_matches_sklearn_on_olivetti(faces, dtype, tol):
    _, W, lam = pca_fit(faces.astype(dtype), 50)
    ref = PCA(50, svd_solver="full").fit(faces)
    # An eigenvalue's error is relative to the LARGEST one.
    assert np.max(np.abs(lam - ref.explained_variance_)) < tol * lam[0]
    assert subspace_gap(W, ref.components_.T) < 100 * tol


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_orthogonality_loss_on_ill_conditioned_data(dtype):
    # u_i . u_j = v_i^T G v_j / (sigma_i sigma_j). G has rounding error of about
    # eps * sigma_1^2, so the allowed error in entry (i, j) of W^T W - I is
    #     C * eps * sigma_1^2 / (sigma_i sigma_j),
    # which on the diagonal is C * eps * (sigma_1 / sigma_i)^2. A fixed
    # tolerance would be wrong: 1e-12 is too strict for trailing components and
    # 0.1 would hide a real bug in the leading ones. C allows for the sums over
    # n terms inside the matrix products.
    X, _ = synthetic_ill_conditioned(smallest=1e-7 if dtype == np.float64 else 1e-3)
    n = len(X)
    _, W, lam = pca_fit(X.astype(dtype), n - 1)
    assert W.shape[1] == n - 1
    W = W.astype(np.float64)
    sigma = np.sqrt(lam.astype(np.float64) * (n - 1))
    allowed = n * np.finfo(dtype).eps * sigma[0] ** 2 / np.outer(sigma, sigma)
    assert np.all(np.abs(W.T @ W - np.eye(n - 1)) <= allowed)
    # The effect must really be there. If someone re-orthonormalises W, this fails.
    leading, trailing = orthogonality_errors(W)
    assert trailing > 100 * leading


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("k", [280, 350])
def test_k_larger_than_rank_on_olivetti(faces, k, dtype):
    with pytest.warns(interfaces.FewerComponentsWarning, match="only 279"):
        mu, W, lam = pca_fit(faces.astype(dtype), k)
    assert W.shape == (4096, 279) and lam.shape == (279,)
    assert all(np.all(np.isfinite(a)) for a in (mu, W, lam))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_repeated_faces_are_dropped_by_the_sigma_rule(dtype):
    # 5 different faces, each 4 times: n - 1 = 19, but the true rank is 4. Only
    # the sqrt(eps) rule can catch this.
    X = np.repeat(np.random.default_rng(1).random((5, 50)), 4, axis=0).astype(dtype)
    with pytest.warns(interfaces.FewerComponentsWarning, match="only 4"):
        _, W, lam = pca_fit(X, 10)
    assert W.shape == (50, 4) and np.all(np.isfinite(W)) and np.all(lam > 0)


def test_below_cutoff_components_are_dropped():
    X, sigma = synthetic_ill_conditioned(smallest=1e-12)
    with pytest.warns(interfaces.FewerComponentsWarning):
        _, W, _ = pca_fit(X, len(X) - 1)
    expected = np.sum(sigma > np.sqrt(np.finfo(float).eps))
    assert abs(W.shape[1] - expected) <= 1


def test_identical_faces_give_no_components():
    with pytest.warns(interfaces.FewerComponentsWarning, match="only 0"):
        _, W, lam = pca_fit(np.full((4, 6), 0.5), 2)
    assert W.shape == (6, 0) and lam.shape == (0,)


def test_bad_input_rejected():
    for X, k in ((np.ones((1, 3)), 1), (np.ones((4, 3)), 0),
                 (np.array([[np.nan], [1.0]]), 1)):
        with pytest.raises(ValueError):
            pca_fit(X, k)


# ------------------------------------------------------------ interface

def test_all_methods_share_one_interface_and_agree():
    X = np.random.default_rng(2).standard_normal((40, 100))
    fits = {name: fit(X, 10) for name, fit in interfaces.pca_methods().items()}
    assert set(fits) == {"covariance", "svd", "snapshot"}
    mu0, W0, lam0 = fits["svd"]
    for mu, W, lam in fits.values():
        assert W.shape == (100, 10)
        np.testing.assert_allclose(mu, mu0, atol=1e-14)
        np.testing.assert_allclose(lam, lam0, rtol=1e-12)
        assert subspace_gap(W, W0) < 1e-11


def test_every_method_returns_fewer_columns_when_k_is_too_large():
    X = np.random.default_rng(3).standard_normal((12, 30))
    for fit in interfaces.pca_methods().values():
        with pytest.warns(interfaces.FewerComponentsWarning, match="only 11"):
            _, W, lam = fit(X, 20)
        assert W.shape == (30, 11) and lam.shape == (11,)


def test_solver_contract():
    A = np.diag([1.0, 5.0, 3.0])
    vals, vecs, n_iter, residuals = interfaces.top_k_eigh(A, 2, 1e-10, 100)
    np.testing.assert_allclose(vals, [5, 3])
    assert vecs.shape == (3, 2) and n_iter >= 1 and residuals.shape == (2,)
    assert np.all(residuals < 1e-10)


def test_stubs_warn_loudly():
    for name in ("top_k_eigh", "pca_covariance", "pca_svd"):
        func = getattr(interfaces, name)
        if not hasattr(func, "stub_for"):
            continue                    # already replaced by the real code
        args = (np.eye(4), 2, 1e-10, 10) if name == "top_k_eigh" else (np.eye(4), 2)
        with pytest.warns(interfaces.TemporaryStubWarning, match="NOT FINAL"):
            func(*args)


def test_replacing_one_name_swaps_the_solver(monkeypatch):
    before = len(interfaces.stubs_in_use())
    was_stub = hasattr(interfaces.top_k_eigh, "stub_for")
    calls = []

    def fake_real_solver(A, k, tol, max_iter):
        calls.append(k)
        vals, vecs = np.linalg.eigh(A)
        return vals[::-1][:k], vecs[:, ::-1][:, :k], 1, np.zeros(k)

    monkeypatch.setattr(interfaces, "top_k_eigh", fake_real_solver)
    with warnings.catch_warnings():
        warnings.simplefilter("error", interfaces.TemporaryStubWarning)
        pca_fit(np.random.default_rng(4).standard_normal((10, 20)), 3)
    assert calls == [3]
    assert len(interfaces.stubs_in_use()) == before - was_stub
