"""Tests for lsfit.py. np.linalg and np.polyfit are used for checking only."""
import numpy as np
import pytest

from eigenfaces.lsfit import back_substitution, fit_loglog, least_squares


def test_back_substitution():
    # 2b = 4 gives b = 2, then 3a + 2 = 5 gives a = 1.
    np.testing.assert_allclose(back_substitution([[3, 1], [0, 2]], [5, 4]), [1, 2])
    rng = np.random.default_rng(0)
    R, y = np.triu(rng.standard_normal((6, 6))) + 3 * np.eye(6), rng.standard_normal(6)
    np.testing.assert_allclose(back_substitution(R, y), np.linalg.solve(R, y), atol=1e-12)


def test_least_squares_matches_numpy():
    rng = np.random.default_rng(1)
    A, y = rng.standard_normal((20, 3)), rng.standard_normal(20)
    np.testing.assert_allclose(least_squares(A, y), np.linalg.lstsq(A, y, rcond=None)[0],
                               atol=1e-12)


def test_exact_power_law():
    sizes = np.array([10, 20, 50, 100, 400])
    fit = fit_loglog(sizes, 3e-6 * sizes ** 2.0)
    assert fit.b == pytest.approx(2) and np.exp(fit.a) == pytest.approx(3e-6)
    assert fit.r2 == pytest.approx(1) and np.all(np.abs(fit.residuals) < 1e-12)
    np.testing.assert_allclose(fit.predict(sizes), 3e-6 * sizes ** 2.0)


def test_noisy_fit_matches_polyfit():
    rng = np.random.default_rng(2)
    sizes = np.array([256, 576, 1024, 2304, 4096, 9216])
    times = 1e-7 * sizes ** 1.7 * np.exp(0.2 * rng.standard_normal(6))
    fit = fit_loglog(sizes, times)
    x, y = np.log(sizes), np.log(times)
    b, a = np.polyfit(x, y, 1)
    assert (fit.a, fit.b) == pytest.approx((a, b), abs=1e-11)
    np.testing.assert_allclose(fit.residuals, y - (a + b * x), atol=1e-11)
    # For a straight line with an intercept, R^2 is the squared correlation.
    assert fit.r2 == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)


def test_bad_input_rejected():
    for sizes, times in (([5, 5, 5], [1, 2, 3]), ([1, 2], [0, 1]), ([1, 2], [1, 2, 3])):
        with pytest.raises(ValueError):
            fit_loglog(sizes, times)
    with pytest.raises(ValueError, match="dependent"):
        back_substitution([[1, 1], [0, 0]], [1, 1])
