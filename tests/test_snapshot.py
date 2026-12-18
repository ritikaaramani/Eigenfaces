"""Tests for snapshot PCA. np.linalg is used only to check the answers."""
import numpy as np
import pytest

from eigenfaces.data import center
from eigenfaces.snapshot import pca_fit

pytestmark = pytest.mark.filterwarnings(
    "ignore::eigenfaces.interfaces.TemporaryStubWarning")

# A small random "dataset": 20 faces of 50 pixels.
X = np.random.default_rng(0).random((20, 50))
K = 5


def reference():
    """Top-K right singular vectors and sigma of Xc, from np.linalg.svd."""
    _, Xc = center(X)
    _, sigma, Ut = np.linalg.svd(Xc, full_matrices=False)
    return Ut[:K].T, sigma[:K]


def test_same_subspace_as_svd():
    # Compare projections W W^T, not columns: each column's sign is arbitrary.
    _, W, _ = pca_fit(X, K)
    U, _ = reference()
    np.testing.assert_allclose(W @ W.T, U @ U.T, atol=1e-10)


def test_eigenvalues_are_sigma_squared_over_n_minus_1():
    _, _, lam = pca_fit(X, K)
    _, sigma = reference()
    np.testing.assert_allclose(lam, sigma ** 2 / (len(X) - 1), rtol=1e-10)


def test_eigenfaces_have_unit_length():
    _, W, _ = pca_fit(X, K)
    np.testing.assert_allclose(np.sum(W * W, axis=0), 1, atol=1e-10)


def test_mean_is_the_mean_face():
    mu, _, _ = pca_fit(X, K)
    np.testing.assert_allclose(mu, X.mean(axis=0))


def test_k_is_capped_at_n_minus_1():
    # Centred rows sum to zero, so 20 faces give at most 19 components.
    _, W, _ = pca_fit(X, 30)
    assert W.shape == (50, 19)
