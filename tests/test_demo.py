"""Runs the Streamlit page without a browser and uses its controls."""
from pathlib import Path

import numpy as np
import pytest

from eigenfaces import config, interfaces, recognition as rec
from experiments.robustness import SEVERITIES

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
DEMO = str(Path(__file__).resolve().parent.parent / "demo.py")


def test_nearest_matches_agree_with_1nn():
    rng = np.random.default_rng(0)
    Q, G = rng.standard_normal((7, 4)), rng.standard_normal((20, 4))
    labels = np.arange(20)
    for metric in config.METRICS:
        index, dist = rec.nearest_matches(Q, G, metric, np.ones(4), m=5)
        assert index.shape == dist.shape == (7, 5)
        assert np.all(np.diff(dist, axis=1) >= 0)
        np.testing.assert_array_equal(
            labels[index[:, 0]], rec.predict_1nn(Q, G, labels, metric, np.ones(4)))


def check_page(app):
    assert not app.exception
    assert len(app.metric) == 5                         # five distances
    assert len(app.success) + len(app.error) == 1       # correct or wrong, not both
    distances = [float(m.value) for m in app.metric]
    assert distances == sorted(distances)
    assert len(app.warning) == bool(interfaces.stubs_in_use())


def test_demo_controls():
    app = AppTest.from_file(DEMO, default_timeout=120).run()
    check_page(app)
    metric, damage = app.sidebar.radio
    for choice in config.METRICS:
        check_page(metric.set_value(choice).run())
    for choice in SEVERITIES:
        check_page(damage.set_value(choice).run())
    check_page(app.sidebar.selectbox[0].set_value("LFW").run())
