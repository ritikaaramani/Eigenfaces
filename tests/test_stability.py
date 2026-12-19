"""Tests for the stability experiment's own helpers (owner: A).
These use synthetic data only, so they need no download."""
import numpy as np

from eigenfaces.data import center
from experiments import stability


def test_synthetic_has_exactly_the_requested_singular_values():
    sigma = np.logspace(0, -3, 10)
    X = stability.synthetic(sigma, n=30, d=80)
    _, Xc = center(X)
    s = np.linalg.svd(Xc, compute_uv=False)     # np.linalg only to check
    np.testing.assert_allclose(s[:10], sigma, rtol=1e-10)
    assert np.all(s[10:] < 1e-12)               # rank is exactly 10


def test_every_method_finds_the_true_rank():
    sigma = np.logspace(0, -2, 8)
    X = stability.synthetic(sigma, n=30, d=80)
    for method in stability.METHODS:
        W, lam, warned = stability.fit(method, X, 15)
        assert W.shape[1] == 8 and warned
        est = stability.singular_values(lam, len(X))
        assert stability.worst_relative_error(est, sigma) < 1e-8


def test_subspace_gap_ignores_signs_and_order():
    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((50, 4)))
    assert stability.subspace_gap(-Q[:, ::-1], Q) < 1e-12
    assert stability.subspace_gap(Q[:, :2], Q[:, 2:]) > 1
