"""Tests for the experiment code itself (not for how good the results are)."""
import numpy as np
import pytest

from eigenfaces import config
from eigenfaces.data import load_olivetti
from experiments import accuracy_vs_k, amplification, robustness


@pytest.mark.parametrize("kind", list(robustness.SEVERITIES))
def test_corruption(kind):
    images = load_olivetti().images[:5]
    before = images.copy()
    np.testing.assert_array_equal(robustness.corrupt(images, kind, 0, 1), images)
    damage = []
    for severity in robustness.SEVERITIES[kind][1:]:
        out = robustness.corrupt(images, kind, severity, 1)
        assert out.shape == images.shape and out.min() >= 0 and out.max() <= 1
        np.testing.assert_array_equal(out, robustness.corrupt(images, kind, severity, 1))
        damage.append(np.mean(np.abs(out - images)))
    assert np.all(np.diff(damage) > 0)          # higher severity, more damage
    np.testing.assert_array_equal(images, before)


def test_occlusion_covers_the_stated_area():
    out = robustness.corrupt(np.ones((4, 64, 64)), "occlusion", 0.2, 0)
    np.testing.assert_allclose(np.mean(out == 0, axis=(1, 2)), 0.2, atol=0.01)


def test_component_errors():
    assert np.all(amplification.component_errors(np.eye(5)[:, :3]) == 0)
    W = np.array([[1.0, 0.1], [0.0, 1.0]])      # u2.u1 = 0.1, |u2|^2 - 1 = 0.01
    np.testing.assert_allclose(amplification.component_errors(W),
                               [0, np.hypot(0.1, 0.01)])


@pytest.mark.parametrize("svd_accuracy,overlap", [(0.9, True), (0.8, False)])
def test_overlap_check(svd_accuracy, overlap, capsys):
    rows, predictions = [], {}
    for method, acc in (("covariance", 0.9), ("svd", svd_accuracy), ("snapshot", 0.9)):
        for metric in config.METRICS:
            rows.append(dict(seed=0, method=method, metric=metric, k=1, accuracy=acc))
            predictions[0, method, metric, 1] = np.array([0])
    assert accuracy_vs_k.check_overlap("x", rows, predictions) == overlap
    assert ("FLAG" in capsys.readouterr().out) != overlap
