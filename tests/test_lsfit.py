"""Tests for lsfit.py. np.linalg and np.polyfit are used here only as references."""
import numpy as np
import pytest

from eigenfaces.lsfit import back_substitution, fit_loglog


def test_back_substitution():
    # 2 b2 = 4 gives b2 = 2, then 3 b1 + 2 = 5 gives b1 = 1.
    np.testing.assert_allclose(back_substitution(np.array([[3.0, 1], [0, 2]]), [5, 4]),
                               [1, 2])
    rng = np.random.default_rng(0)
    R, y = np.triu(rng.standard_normal((6, 6))) + 3 * np.eye(6), rng.standard_normal(6)
    np.testing.assert_allclose(back_substitution(R, y), np.linalg.solve(R, y), atol=1e-12)


def test_exact_power_law():
    sizes = np.array([10, 20, 50, 100, 400])
    slope, intercept, residuals, r2 = fit_loglog(sizes, 3e-6 * sizes ** 2.0)
    assert slope == pytest.approx(2) and np.exp(intercept) == pytest.approx(3e-6)
    assert r2 == pytest.approx(1) and np.all(np.abs(residuals) < 1e-12)


def test_noisy_fit_matches_polyfit():
    rng = np.random.default_rng(2)
    sizes = np.array([256, 576, 1024, 2304, 4096, 9216])
    times = 1e-7 * sizes ** 1.7 * np.exp(0.2 * rng.standard_normal(6))
    slope, intercept, residuals, r2 = fit_loglog(sizes, times)
    x, y = np.log(sizes), np.log(times)
    b, a = np.polyfit(x, y, 1)
    assert (slope, intercept) == pytest.approx((b, a), abs=1e-11)
    np.testing.assert_allclose(residuals, y - (a + b * x), atol=1e-11)
    # For a straight line with an intercept, R^2 is the squared correlation.
    assert r2 == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
